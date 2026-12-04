# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HyperConnection (Gated Residual) utilities for the AMD model variant.

Implements the HyperConnection residual scheme proposed in
"HyperConnections" (https://arxiv.org/abs/2409.19606). This AMD variant
delays each HC combine to the following HC mix boundary. HC glue kernels,
including fused combine+RMSNorm, live in `ops/hc.py`; projections remain
standard vLLM Linear modules.

Hidden states between layers have shape `[..., HC*HS]` with HS inner
(HC outer, HS inner — checkpoint-native layout).

Typical usage inside a transformer decoder layer::

    self.attn_hc = GatedResidual(hc_config)

    hidden_states, block_input, injection = self.attn_hc.mix(hidden_states)
    attention_output = attention(block_input)
    hidden_states, block_input, injection = self.mlp_hc.combine_and_mix(
        hidden_states, attention_output, injection
    )
"""

import torch
from torch import nn

import vllm.envs as envs
from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import get_current_vllm_config
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    ReplicatedLinear,
)
from vllm.model_executor.layers.utils import rocm_unquantized_gemm_impl
from vllm.model_executor.models.utils import maybe_prefix
from vllm.utils.torch_utils import direct_register_custom_op

from ..common.hyperconnection import (
    GroupedGemmaRMSNorm,
    HyperConnectionConfig,
)
from .ops.hc import (
    _grouped_gemma_rmsnorm,
    _hc_combine_norm,
    _hc_gate_mix,
    _hc_silu,
    grouped_gemma_rmsnorm,
    hc_combine,
    hc_combine_norm,
    hc_gate_mix,
    hc_silu,
    hc_up_gate_mix,
    hc_up_gate_mix_supported,
)

logger = init_logger(__name__)


def _hc_two_stage_combine_and_mix(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor,
    norm_weight: torch.Tensor,
    w_down_inject: torch.Tensor,
    w_down_inject_folded: torch.Tensor,
    w_up: torch.Tensor,
    eps: float,
    hc_count: int,
    hc_lowrank: int,
    max_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # The graph is compiled for a symbolic token count, so the choice between
    # the skinny decode kernels and the Triton chain has to be made here.
    if 1 <= residual.shape[0] <= max_tokens:
        return rocm_aiter_ops.hc_two_stage_combine_and_mix(
            residual=residual,
            block_output=block_output,
            injection=injection,
            norm_weight=norm_weight,
            w_down_inject_folded=w_down_inject_folded,
            w_up=w_up,
            hc_count=hc_count,
            hc_lowrank=hc_lowrank,
            eps=eps,
        )

    out, xn = _hc_combine_norm(
        residual, block_output, injection, norm_weight, eps, hc_count
    )
    down = rocm_unquantized_gemm_impl(xn, w_down_inject)
    lowrank = _hc_silu(down[:, :hc_lowrank], hc_count)
    gate = rocm_unquantized_gemm_impl(lowrank, w_up)
    block_input = _hc_gate_mix(xn, gate, hc_count)
    return out, block_input, down[:, hc_lowrank : hc_lowrank + hc_count]


def _hc_two_stage_combine_and_mix_fake(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor,
    norm_weight: torch.Tensor,
    w_down_inject: torch.Tensor,
    w_down_inject_folded: torch.Tensor,
    w_up: torch.Tensor,
    eps: float,
    hc_count: int,
    hc_lowrank: int,
    max_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Both paths return the injection as a column slice of the down output,
    # and Inductor checks the real strides against these.
    n, dim = residual.shape
    down = residual.new_empty((n, w_down_inject.shape[0]))
    return (
        residual.new_empty(residual.shape),
        residual.new_empty((n, dim // hc_count)),
        down[:, hc_lowrank : hc_lowrank + hc_count],
    )


direct_register_custom_op(
    op_name="qwen4_exp_hc_two_stage_combine_and_mix",
    op_func=_hc_two_stage_combine_and_mix,
    fake_impl=_hc_two_stage_combine_and_mix_fake,
)


# --- radiance: native gfx1201 BF16-WMMA fused HC combine_and_mix ---
def _radiance_hc_combine_and_mix(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor,
    norm_weight: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    eps: float,
    hc_count: int,
    hc_lowrank: int,
    n_inject: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    import radiance_qwen4_hc_dispatch as _rhc

    res = _rhc.run_combine_and_mix(
        residual,
        block_output,
        injection,
        norm_weight,
        w_down,
        w_up,
        eps,
        hc_count,
        hc_lowrank,
        n_inject,
    )
    if res is not None:
        return res
    cn = _rhc.run_combine_norm_prefill(
        residual, block_output, injection, norm_weight, eps, hc_count
    )
    if cn is not None:
        out, xn = cn
    else:
        out, xn = _hc_combine_norm(
            residual, block_output, injection, norm_weight, eps, hc_count
        )
    down = rocm_unquantized_gemm_impl(xn, w_down)
    si = _rhc.run_silu_split_inj(down, hc_lowrank, n_inject, hc_count)
    if si is not None:
        lowrank, new_inj = si
    else:
        lowrank = _hc_silu(down[:, :hc_lowrank], hc_count)
        new_inj = (
            down[:, hc_lowrank : hc_lowrank + n_inject].contiguous()
            if n_inject > 0
            else residual.new_empty((residual.shape[0], 0))
        )
    if hc_up_gate_mix_supported(w_up, hc_count):
        block_input = hc_up_gate_mix(lowrank, xn, w_up)
    else:
        gate = rocm_unquantized_gemm_impl(lowrank, w_up)
        block_input = _hc_gate_mix(xn, gate, hc_count)
    return out, block_input, new_inj


def _radiance_hc_combine_and_mix_fake(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor,
    norm_weight: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    eps: float,
    hc_count: int,
    hc_lowrank: int,
    n_inject: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n, dim = residual.shape
    return (
        residual.new_empty(residual.shape),
        residual.new_empty((n, dim // hc_count)),
        residual.new_empty((n, n_inject)),
    )


direct_register_custom_op(
    op_name="radiance_qwen4_hc_combine_and_mix",
    op_func=_radiance_hc_combine_and_mix,
    fake_impl=_radiance_hc_combine_and_mix_fake,
)


def _hc_unfused_mix(
    xn: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc_count: int,
    hc_lowrank: int,
    n_inject: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    down = rocm_unquantized_gemm_impl(xn, w_down)
    lowrank = _hc_silu(down[:, :hc_lowrank], hc_count)
    if hc_up_gate_mix_supported(w_up, hc_count):
        block_input = hc_up_gate_mix(lowrank, xn, w_up)
    else:
        gate = rocm_unquantized_gemm_impl(lowrank, w_up)
        block_input = _hc_gate_mix(xn, gate, hc_count)
    return block_input, down[:, hc_lowrank : hc_lowrank + n_inject]


def _hc_fused_combine_and_mix(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor,
    norm_weight: torch.Tensor,
    w_down: torch.Tensor,
    w_down_folded: torch.Tensor | None,
    w_up: torch.Tensor,
    fused_down: torch.Tensor,
    fused_up: torch.Tensor,
    fused_w1: torch.Tensor,
    eps: float,
    hc_count: int,
    hc_lowrank: int,
    n_inject: int,
    two_stage_max_tokens: int,
    fused_max_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # The graph is compiled for a symbolic token count, so the choice between
    # the two-stage, fused and unfused kernels has to be made here. Every
    # branch returns the injection as a column slice of a
    # [tokens, w_down.shape[0]] buffer.
    num_tokens = residual.shape[0]
    if w_down_folded is not None and 1 <= num_tokens <= two_stage_max_tokens:
        return rocm_aiter_ops.hc_two_stage_combine_and_mix(
            residual=residual,
            block_output=block_output,
            injection=injection,
            norm_weight=norm_weight,
            w_down_inject_folded=w_down_folded,
            w_up=w_up,
            hc_count=hc_count,
            hc_lowrank=hc_lowrank,
            eps=eps,
        )
    if 1 <= num_tokens <= _HC_FUSED_TWO_KERNEL_MAX_TOKENS and fused_max_tokens:
        from amd_kernels.norm import hc_combine_mix

        out, block_input, injection = hc_combine_mix(
            residual.contiguous(),
            block_output.contiguous(),
            injection,
            fused_down,
            fused_up,
            fused_w1,
            hc_lowrank,
            n_inject,
            eps,
        )
        return out, block_input, injection
    if 1 <= num_tokens <= fused_max_tokens:
        from amd_kernels.norm import hc_apply_inject, hc_mix

        out, sumsq = hc_apply_inject(
            residual.contiguous(),
            block_output.contiguous(),
            injection,
            rank=hc_lowrank,
        )
        block_input, injection = hc_mix(
            out, fused_down, fused_up, fused_w1, hc_lowrank, n_inject, eps, sumsq
        )
        return out, block_input, injection

    out, xn = _hc_combine_norm(
        residual, block_output, injection, norm_weight, eps, hc_count
    )
    block_input, injection = _hc_unfused_mix(
        xn, w_down, w_up, hc_count, hc_lowrank, n_inject
    )
    return out, block_input, injection


def _hc_fused_combine_and_mix_fake(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor,
    norm_weight: torch.Tensor,
    w_down: torch.Tensor,
    w_down_folded: torch.Tensor | None,
    w_up: torch.Tensor,
    fused_down: torch.Tensor,
    fused_up: torch.Tensor,
    fused_w1: torch.Tensor,
    eps: float,
    hc_count: int,
    hc_lowrank: int,
    n_inject: int,
    two_stage_max_tokens: int,
    fused_max_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n, dim = residual.shape
    down = residual.new_empty((n, w_down.shape[0]))
    return (
        residual.new_empty(residual.shape),
        residual.new_empty((n, dim // hc_count)),
        down[:, hc_lowrank : hc_lowrank + n_inject],
    )


direct_register_custom_op(
    op_name="qwen4_exp_hc_fused_combine_and_mix",
    op_func=_hc_fused_combine_and_mix,
    fake_impl=_hc_fused_combine_and_mix_fake,
)


def _hc_fused_mix(
    hidden_states: torch.Tensor,
    norm_weight: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    fused_down: torch.Tensor,
    fused_up: torch.Tensor,
    fused_w1: torch.Tensor,
    eps: float,
    hc_count: int,
    hc_lowrank: int,
    n_inject: int,
    fused_max_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_tokens = hidden_states.shape[0]
    if 1 <= num_tokens <= _HC_FUSED_TWO_KERNEL_MAX_TOKENS and fused_max_tokens:
        from amd_kernels.norm import hc_combine_mix

        _, block_input, injection = hc_combine_mix(
            hidden_states.contiguous(),
            None,
            None,
            fused_down,
            fused_up,
            fused_w1,
            hc_lowrank,
            n_inject,
            eps,
        )
        return block_input, injection
    if 1 <= num_tokens <= fused_max_tokens:
        from amd_kernels.norm import hc_mix

        return hc_mix(
            hidden_states.contiguous(),
            fused_down,
            fused_up,
            fused_w1,
            hc_lowrank,
            n_inject,
            eps,
        )
    xn = _grouped_gemma_rmsnorm(hidden_states, norm_weight, eps, hc_count)
    return _hc_unfused_mix(xn, w_down, w_up, hc_count, hc_lowrank, n_inject)


def _hc_fused_mix_fake(
    hidden_states: torch.Tensor,
    norm_weight: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    fused_down: torch.Tensor,
    fused_up: torch.Tensor,
    fused_w1: torch.Tensor,
    eps: float,
    hc_count: int,
    hc_lowrank: int,
    n_inject: int,
    fused_max_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    n, dim = hidden_states.shape
    down = hidden_states.new_empty((n, w_down.shape[0]))
    return (
        hidden_states.new_empty((n, dim // hc_count)),
        down[:, hc_lowrank : hc_lowrank + n_inject],
    )


direct_register_custom_op(
    op_name="qwen4_exp_hc_fused_mix",
    op_func=_hc_fused_mix,
    fake_impl=_hc_fused_mix_fake,
)

# Token counts per path with the fused kernels (MI355X, Qwen4-35B-A3B HC sites,
# K=8192 R=256, us per site): the AITER two-stage kernels win up to 2 tokens
# (7.9 at 1), the two-kernel fused site up to 16 (9.7 at 8 vs 17.5 unfused), the
# four-kernel site up to 192 (21.3 at 128 vs 24.7), and the unfused chain above.
_HC_TWO_STAGE_MAX_TOKENS_WITH_FUSED = 2
_HC_FUSED_TWO_KERNEL_MAX_TOKENS = 16
_HC_FUSED_MAX_TOKENS = 192
# (n_inject, eps) shapes whose FlyDSL kernels were compiled for every row bucket.
_hc_fused_prewarmed: set[tuple[int, int, int, float]] = set()


# ---------------------------------------------------------------------------
# Gated-residual variant
# ---------------------------------------------------------------------------
class GatedResidual(nn.Module):
    """Gated HyperConnection with learnable low-rank mixing and injection.

    `combine_and_mix()` runs the pre pipeline (grouped GemmaRMSNorm -> merged
    low-rank down+inject GEMM -> silu -> up GEMM -> sigmoid -> gated mean
    over the HC streams). When passed a pending block output and an injection,
    it fuses their residual combine with the RMSNorm. Final mixers use
    `use_combine=False` and do not produce a new injection.

    Weights: the norm owns the grouped GemmaRMSNorm affine; the projections
    are vLLM Linear modules (merged replicated linear for down+inject), so
    GEMM dispatch (e.g. the low-latency skinny GEMM) applies through the
    standard quant_method mechanism.
    """

    w_down_inject_folded: torch.Tensor

    def __init__(
        self,
        config: HyperConnectionConfig,
        use_combine: bool = True,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.hc_lowrank = config.hc_lowrank
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        self.use_combine = use_combine

        norm_size = (
            self.hyper_hidden_size if config.hc_per_branch_norm else config.hidden_size
        )
        group_size = config.hidden_size if config.hc_per_branch_norm else None
        # Normalize each H-sized HC stream independently while retaining a
        # separate affine weight for every element of the HC*H layout.
        self.hc_norm = GroupedGemmaRMSNorm(
            norm_size,
            eps=config.rms_norm_eps,
            group_size=group_size,
            dtype=config.params_dtype,
        )

        # -- vLLM Linear weights --------------------------------------------
        # The merged skinny-GEMM shape is physically padded to 16 rows for
        # alignment and efficient backend dispatch.
        self.pad_size = (-(self.hc_lowrank + self.hc_count)) % 16 if use_combine else 0
        if use_combine:
            self.input_mix_weight_down_block_inject = MergedColumnParallelLinear(
                self.hyper_hidden_size,
                [self.hc_lowrank, self.hc_count],
                padding_size=self.pad_size,
                bias=False,
                params_dtype=config.params_dtype,
                quant_config=None,
                prefix=maybe_prefix(prefix, "input_mix_weight_down_block_inject"),
                return_bias=False,
                disable_tp=True,
            )
        else:
            self.input_mix_weight_down = ReplicatedLinear(
                self.hyper_hidden_size,
                self.hc_lowrank,
                bias=False,
                params_dtype=config.params_dtype,
                quant_config=None,
                prefix=maybe_prefix(prefix, "input_mix_weight_down"),
                return_bias=False,
            )
        self.input_mix_weight_up = ReplicatedLinear(
            self.hc_lowrank,
            self.hyper_hidden_size,
            bias=False,
            params_dtype=config.params_dtype,
            quant_config=None,
            prefix=maybe_prefix(prefix, "input_mix_weight_up"),
            return_bias=False,
        )

        # The two-stage skinny decode kernels need the norm affine folded into
        # the down+inject weight; process_weights_after_loading fills it.
        # Under VLLM_BATCH_INVARIANT this stays off, because the token-count
        # dispatch in the op would make outputs depend on batch size. The
        # kernels take only bf16 weights and activations.
        model_config = get_current_vllm_config().model_config
        act_dtype = config.params_dtype if model_config is None else model_config.dtype
        self.hc_two_stage_max_tokens = 0
        if (
            use_combine
            and not envs.VLLM_BATCH_INVARIANT
            and config.params_dtype == act_dtype == torch.bfloat16
            and rocm_aiter_ops.is_hc_two_stage_enabled()
        ):
            down_rows = self.hc_lowrank + self.hc_count + self.pad_size
            self.hc_two_stage_max_tokens = rocm_aiter_ops.hc_two_stage_max_tokens(
                self.hyper_hidden_size, down_rows, self.hc_count, self.hc_lowrank
            )
            if self.hc_two_stage_max_tokens:
                self.register_buffer(
                    "w_down_inject_folded",
                    torch.empty(
                        down_rows, self.hyper_hidden_size, dtype=config.params_dtype
                    ),
                    persistent=False,
                )
                logger.info_once(
                    "Using AITER FlyDSL two-stage HC combine_and_mix for <= %d tokens.",
                    self.hc_two_stage_max_tokens,
                )
            else:
                logger.warning_once(
                    "AITER FlyDSL two-stage HC combine_and_mix does not support "
                    "hidden size %d with hc_count %d and hc_lowrank %d; using "
                    "the Triton kernels.",
                    self.hyper_hidden_size,
                    self.hc_count,
                    self.hc_lowrank,
                )

        # Fused FlyDSL HC from amd-kernels (amd_kernels.norm.hc_mix_*): the
        # combine is elementwise and the grouped RMSNorm, down+inject, SiLU, up,
        # gate and stream mean run in two or four kernels.
        # process_weights_after_loading packs its weights.
        self.n_inject = self.hc_count if use_combine else 0
        self.hc_fused_max_tokens = 0
        if (
            not envs.VLLM_BATCH_INVARIANT
            and config.params_dtype == act_dtype == torch.bfloat16
            and rocm_aiter_ops.is_hc_fused_enabled()
        ):
            from amd_kernels.norm import hc_mix_down_rows, hc_mix_layer_blocker

            down_rows = self.hc_lowrank + self.n_inject + self.pad_size
            reason = (
                "hc_count must be 4"
                if self.hc_count != 4
                else hc_mix_layer_blocker(
                    self.hidden_size, self.hc_lowrank, self.n_inject
                )
            )
            if reason is None and down_rows != hc_mix_down_rows(
                self.hc_lowrank, self.n_inject
            ):
                reason = f"{down_rows} down rows"
            if reason is None:
                self.hc_fused_max_tokens = _HC_FUSED_MAX_TOKENS
                if self.hc_two_stage_max_tokens:
                    self.hc_two_stage_max_tokens = min(
                        self.hc_two_stage_max_tokens,
                        _HC_TWO_STAGE_MAX_TOKENS_WITH_FUSED,
                    )
                logger.info_once(
                    "Using amd-kernels fused HC for <= %d tokens (AITER two-stage "
                    "HC for <= %d).",
                    self.hc_fused_max_tokens,
                    self.hc_two_stage_max_tokens,
                )
            else:
                logger.warning_once(
                    "amd-kernels fused HC declined (%s); using the unfused kernels.",
                    reason,
                )

    # hc_norm.weight requires grad, so outside no_grad the fold would keep its
    # fp32 intermediates alive through the buffer's autograd graph.
    @torch.no_grad()
    def process_weights_after_loading(self) -> None:
        if self.hc_two_stage_max_tokens:
            w_down_inject = self.input_mix_weight_down_block_inject.weight
            assert isinstance(w_down_inject, torch.Tensor)
            self.w_down_inject_folded.copy_(
                rocm_aiter_ops.hc_fold_norm_weight(
                    w_down_inject, self.hc_norm.weight, self.hc_count
                )
            )
        if self.hc_fused_max_tokens:
            from amd_kernels.norm import pack_hc_mix_weights, warmup_hc_mix

            w_down = self._w_down
            r, ni = self.hc_lowrank, self.n_inject
            down, up, w1 = pack_hc_mix_weights(
                w_down[:r],
                self.input_mix_weight_up.weight,
                w_down[r : r + ni] if ni else None,
                self.hc_norm.weight,
            )
            self.register_buffer("hc_fused_down", down, persistent=False)
            self.register_buffer("hc_fused_up", up, persistent=False)
            self.register_buffer("hc_fused_w1", w1, persistent=False)
            eps = float(self.config.rms_norm_eps)
            key = (self.hyper_hidden_size, r, ni, eps)
            if key not in _hc_fused_prewarmed:
                # Compile every row bucket now: none may compile in a graph capture.
                warmup_hc_mix(
                    down,
                    up,
                    w1,
                    r,
                    ni,
                    eps,
                    down.device,
                    _HC_FUSED_TWO_KERNEL_MAX_TOKENS,
                )
                _hc_fused_prewarmed.add(key)

    @property
    def _w_down(self) -> torch.Tensor:
        linear = (
            self.input_mix_weight_down_block_inject
            if self.use_combine
            else self.input_mix_weight_down
        )
        return linear.weight

    @property
    def _use_fused(self) -> bool:
        # LoRA wraps the projections after __init__, and the ops read their
        # weights directly, which would skip the adapter's delta.
        down_cls = MergedColumnParallelLinear if self.use_combine else ReplicatedLinear
        down = (
            self.input_mix_weight_down_block_inject
            if self.use_combine
            else self.input_mix_weight_down
        )
        return (
            self.hc_fused_max_tokens > 0
            and type(self.input_mix_weight_up) is ReplicatedLinear
            and type(down) is down_cls
        )

    def mix(
        self, hidden_states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if self._use_fused:
            block_input, injection = torch.ops.vllm.qwen4_exp_hc_fused_mix(
                hidden_states,
                self.hc_norm.weight,
                self._w_down,
                self.input_mix_weight_up.weight,
                self.hc_fused_down,
                self.hc_fused_up,
                self.hc_fused_w1,
                self.config.rms_norm_eps,
                self.hc_count,
                self.hc_lowrank,
                self.n_inject,
                self.hc_fused_max_tokens,
            )
            return (
                hidden_states,
                block_input,
                injection if self.use_combine else None,
            )
        xn = grouped_gemma_rmsnorm(
            hidden_states,
            self.hc_norm.weight,
            self.config.rms_norm_eps,
            self.hc_count,
        )

        if self.use_combine:
            # produce injection logits for combine
            split_sizes = [self.hc_lowrank, self.hc_count, self.pad_size]
            down_and_injection = self.input_mix_weight_down_block_inject(xn)
            lowrank, injection, _ = down_and_injection.split(split_sizes, dim=-1)
        else:
            lowrank = self.input_mix_weight_down(xn)
            injection = None

        lowrank = hc_silu(lowrank, self.hc_count)
        gate = self.input_mix_weight_up(lowrank)  # [M, D]
        block_input = hc_gate_mix(xn, gate, self.hc_count)

        return hidden_states, block_input, injection

    def combine_and_mix(
        self,
        hidden_states: torch.Tensor,
        prev_block_output: torch.Tensor,
        prev_injection: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Consume a pending combine, then prepare the next block input.

        `hidden_states` is the multi-stream state from before the pending
        block's mix. Its combine with `block_output` is fused with this
        module's input RMSNorm.
        """
        if self._use_fused:
            hidden_states, block_input, injection = (
                torch.ops.vllm.qwen4_exp_hc_fused_combine_and_mix(
                    hidden_states,
                    prev_block_output,
                    prev_injection,
                    self.hc_norm.weight,
                    self._w_down,
                    self.w_down_inject_folded if self.hc_two_stage_max_tokens else None,
                    self.input_mix_weight_up.weight,
                    self.hc_fused_down,
                    self.hc_fused_up,
                    self.hc_fused_w1,
                    self.config.rms_norm_eps,
                    self.hc_count,
                    self.hc_lowrank,
                    self.n_inject,
                    self.hc_two_stage_max_tokens,
                    self.hc_fused_max_tokens,
                )
            )
            return (
                hidden_states,
                block_input,
                injection if self.use_combine else None,
            )
        if (
            self.hc_two_stage_max_tokens
            # LoRA wraps the projections after __init__, and the op reads their
            # weights directly, which would skip the adapter's delta.
            and isinstance(self.input_mix_weight_up, ReplicatedLinear)
            and isinstance(
                self.input_mix_weight_down_block_inject, MergedColumnParallelLinear
            )
        ):
            return torch.ops.vllm.qwen4_exp_hc_two_stage_combine_and_mix(
                hidden_states,
                prev_block_output,
                prev_injection,
                self.hc_norm.weight,
                self.input_mix_weight_down_block_inject.weight,
                self.w_down_inject_folded,
                self.input_mix_weight_up.weight,
                self.config.rms_norm_eps,
                self.hc_count,
                self.hc_lowrank,
                self.hc_two_stage_max_tokens,
            )

        # --- radiance: native gfx1201 BF16-WMMA fused HC combine_and_mix ---
        if (
            self.hc_lowrank == 256
            and self.hc_count <= 4
            and isinstance(self.input_mix_weight_up, ReplicatedLinear)
            and (
                isinstance(
                    self.input_mix_weight_down_block_inject, MergedColumnParallelLinear
                )
                if self.use_combine
                else isinstance(self.input_mix_weight_down, ReplicatedLinear)
            )
        ):
            w_down = (
                self.input_mix_weight_down_block_inject.weight
                if self.use_combine
                else self.input_mix_weight_down.weight
            )
            hidden_states, block_input, injection = (
                torch.ops.vllm.radiance_qwen4_hc_combine_and_mix(
                    hidden_states,
                    prev_block_output,
                    prev_injection,
                    self.hc_norm.weight,
                    w_down,
                    self.input_mix_weight_up.weight,
                    self.config.rms_norm_eps,
                    self.hc_count,
                    self.hc_lowrank,
                    self.n_inject,
                )
            )
            return (
                hidden_states,
                block_input,
                injection if self.use_combine else None,
            )

        hidden_states, xn = hc_combine_norm(
            hidden_states,
            prev_block_output,
            prev_injection,
            self.hc_norm.weight,
            self.config.rms_norm_eps,
            self.hc_count,
        )

        if self.use_combine:
            # produce injection logits for combine
            split_sizes = [self.hc_lowrank, self.hc_count, self.pad_size]
            down_and_injection = self.input_mix_weight_down_block_inject(xn)
            lowrank, injection, _ = down_and_injection.split(split_sizes, dim=-1)
        else:
            lowrank = self.input_mix_weight_down(xn)
            injection = None

        lowrank = hc_silu(lowrank, self.hc_count)
        gate = self.input_mix_weight_up(lowrank)  # [M, D]
        block_input = hc_gate_mix(xn, gate, self.hc_count)

        return hidden_states, block_input, injection

    def combine(
        self,
        hidden_states: torch.Tensor,
        block_output: torch.Tensor,
        injection: torch.Tensor,
    ) -> torch.Tensor:
        return hc_combine(hidden_states, block_output, injection, self.hc_count)

    @property
    def hyper_hidden_size(self) -> int:
        return self.hc_count * self.hidden_size


__all__ = [
    "GatedResidual",
    "GroupedGemmaRMSNorm",
    "HyperConnectionConfig",
]
