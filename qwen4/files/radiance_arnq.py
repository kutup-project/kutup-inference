"""FP8 residual-stream contract: fuse each RowParallel linear's post-all-reduce epilogue.

WHAT. In the stock graph every o_proj/out_proj/down_proj does: all-reduce -> traced
(residual add + Gemma rms_norm) -> traced per-token fp8 quant -> the next radiance linear.
At decode M=8 that epilogue is 2-3 inductor kernels tiled for the M=8192 compile hint
(XBLOCK=1: ~4.4 us active + 2 dispatch gaps per site, 128 sites per step). This module
replaces it with ONE custom op per site: AR (r4d, unchanged) + radiance_add_rms_quant, a HIP
kernel measured BIT-IDENTICAL to the traced reference on every production shape (q codes,
scales, and residual all exact — see ~/mxfp4_work escha? no: scratchpad arnq_test.py) at
~2.4 us/launch.

CONTRACT. Layers exchange (partial_down, residual) instead of (hidden, residual): layer i's
down_proj stops reducing, and layer i+1 STARTS by finishing the epilogue with its OWN
input_layernorm weight — no cross-layer weight reach, and the model loop's 2-tuple contract
survives because a partial sum has the same shape as a reduced one. Inside a layer, the
epilogue's (q_fp8, scale) tuple flows through vLLM's Linear.forward untouched (verified: both
Column/RowParallel pass input_ straight to quant_method.apply) into our apply_weights, which
unpacks it onto the pq kernel path. The LAST layer keeps the stock contract end-to-end so
model.norm and the dflash drafter's last_hidden_states see exactly what they see today.

GUARDS (install skips, loudly, if any fail): pp==1, no aux_hidden_state_layers, no
layer_scale, no sequence-parallel MoE, MLP.expert_gate is None, gdnmerge merged the GDN
in_proj (its forward is ours to make tuple-aware), and every consumer linear of a streamed
site runs the radiance W4A8 kernel (radiance_wref present).

RADIANCE_FP8_STREAM=1 enables. Changes the traced graph -> cache dir must be keyed (-fp8s).

TP=1 (2026-09-16). There is no all-reduce to absorb, but the epilogue is the same three traced
inductor kernels per site (128 sites per step) and the same silu*up+quant and GDN norm+quant
producers, so the contract pays there too: ar_add_rms_quant takes its plain arm (the
tensor_model_parallel_all_reduce it calls is the identity at world size 1) and every other piece
is TP-agnostic. Gated separately -- RADIANCE_FP8_STREAM_TP1=1 (default) -- so the TP>=2 path is
untouched by construction: nothing below reads the TP=1 knob unless world size is 1. The launcher
keys the compile cache on it (-tp1s) because the traced graph changes and the -fp8s dir on a TP=1
host already holds the stock graph from before this arm existed.
"""
import os
import sys

import torch

ENABLED = os.environ.get("RADIANCE_FP8_STREAM", "0") == "1"
# TP=1 only: the epilogue contract without an all-reduce in it. Never consulted at TP>=2.
ENABLED_TP1 = os.environ.get("RADIANCE_FP8_STREAM_TP1", "1") == "1"
# Standalone fused silu(gate)*up + per-token FP8 quant for standard SwiGLU MLPs (e.g. Muse-Glimmer)
# that cannot use the full AR+RMSNorm stream (sandwich norms / aux taps).
SILU_MUL_QUANT = os.environ.get("RADIANCE_SILU_MUL_QUANT", "0") == "1"
# Fused Gemma2-style sandwich norm epilogue (post_norm + res_add + next_norm + FP8 quant) for Muse-Glimmer.
SANDWICH_QUANT = os.environ.get("RADIANCE_SANDWICH_QUANT", "0") == "1"


def _log(msg):
    sys.stderr.write(f"[radiance.fp8stream] {msg}\n")
    sys.stderr.flush()


def _ext():
    import radiance_mxfp4
    return radiance_mxfp4._ext


_COMM = [None]


def _radiance_comm():
    """The RadianceAllreduce instance, if it exists, is enabled, and carries the nq kernel."""
    if _COMM[0] is None:
        try:
            from vllm.distributed.parallel_state import get_tp_group
            comm = getattr(get_tp_group().device_communicator, "radiance_comm", None)
            # world_size == 2: the fused epilogue kernel is the 2-rank one; at TP=3 (dummy-head
            # padding, radiance_tp3pad) the fallback arm below does plain AR + the standalone
            # epilogue kernel, which is TP-agnostic. A 3-rank _nq port is phase 2 of the plan.
            ok = (comm is not None and not comm.disabled
                  and getattr(comm, "world_size", 0) == 2
                  and hasattr(comm._ext, "ar_oneshot_2rank_exact_nq"))
            _COMM[0] = comm if ok else False
        except Exception:                           # noqa: BLE001
            _COMM[0] = False
    return _COMM[0] or None


@torch.library.custom_op("radiance::ar_add_rms_quant", mutates_args=())
def ar_add_rms_quant(y: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor,
                     eps: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    M, K = y.shape
    residual = residual.contiguous()
    import radiance_mxfp4 as _rm
    # Fragment-tiled output for the prefill GEMM (see radiance_mxfp4.A_TILED_MIN_M). The storage
    # is padded to 16 rows (the tiling writes whole fragments); the returned q is the [M, K] VIEW
    # so the op's real and fake shapes agree. The decode fast path below is never tiled (the
    # threshold is asserted > 512).
    tiled = _rm.a_tiled_wanted(M)
    if tiled:
        q = torch.empty(((M + 15) // 16 * 16, K), dtype=torch.float8_e4m3fn, device=y.device)[:M]
    else:
        q = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=y.device)
    sc = torch.empty((M,), dtype=torch.float32, device=y.device)
    ro = torch.empty((M, K), dtype=residual.dtype, device=y.device)
    stream = torch.cuda.current_stream().cuda_stream
    c = _radiance_comm()
    # Decode fast path: AR + the whole epilogue in ONE kernel (libr4d exact_nq, one block per
    # row -- rx4). The branch is shape/dtype-only, so both TP ranks take the same side every
    # call and the per-block seq counters stay in lockstep. Prefill (M > 512) falls through to
    # the plain AR (which routes big messages to wht6) + the standalone epilogue kernel.
    if (c is not None and y.dtype == torch.bfloat16 and y.is_contiguous()
            and M <= 512 and K % 8 == 0 and K <= 10240
            and y.numel() * 2 <= c.max_bytes):
        c._ext.ar_oneshot_2rank_exact_nq(
            c._peer_scratch, c._scratch, c._peer_flags, c._flags,
            c._seq.data_ptr(), c.slot16, y.data_ptr(), residual.data_ptr(),
            weight.data_ptr(), q.data_ptr(), sc.data_ptr(), ro.data_ptr(),
            M, K, eps, stream, c.drain, c.acq)
        return q, sc, ro
    from vllm.distributed import tensor_model_parallel_all_reduce as _ar
    y = _ar(y)
    _ext().launch_add_rms_quant(y.data_ptr(), residual.data_ptr(), weight.data_ptr(),
                                q.data_ptr(), sc.data_ptr(), ro.data_ptr(), M, K, eps,
                                stream, 1 if tiled else 0)
    if tiled:
        _rm.a_tiled_register(q, M, K)
    return q, sc, ro


@ar_add_rms_quant.register_fake
def _(y, residual, weight, eps):
    M, K = y.shape
    return (torch.empty((M, K), dtype=torch.float8_e4m3fn, device=y.device),
            torch.empty((M,), dtype=torch.float32, device=y.device),
            torch.empty((M, K), dtype=residual.dtype, device=y.device))


@torch.library.custom_op("radiance::silu_mul_quant", mutates_args=())
def silu_mul_quant(gu: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    M, N2 = gu.shape
    N = N2 // 2
    import radiance_mxfp4 as _rm
    tiled = _rm.a_tiled_wanted(M)                     # see ar_add_rms_quant
    if tiled:
        q = torch.empty(((M + 15) // 16 * 16, N), dtype=torch.float8_e4m3fn, device=gu.device)[:M]
    else:
        q = torch.empty((M, N), dtype=torch.float8_e4m3fn, device=gu.device)
    sc = torch.empty((M,), dtype=torch.float32, device=gu.device)
    _ext().launch_silu_mul_quant(gu.contiguous().data_ptr(), q.data_ptr(), sc.data_ptr(),
                                 M, N, torch.cuda.current_stream().cuda_stream, 1 if tiled else 0)
    if tiled:
        _rm.a_tiled_register(q, M, N)
    return q, sc


@silu_mul_quant.register_fake
def _(gu):
    M, N2 = gu.shape
    return (torch.empty((M, N2 // 2), dtype=torch.float8_e4m3fn, device=gu.device),
            torch.empty((M,), dtype=torch.float32, device=gu.device))


@torch.library.custom_op("radiance::sandwich_rms_quant", mutates_args=())
def sandwich_rms_quant(y: torch.Tensor, residual: torch.Tensor, w_post: torch.Tensor,
                       w_pre: torch.Tensor, eps_post: float,
                       eps_pre: float, uses: int = 1) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    M, K = y.shape
    y = y.contiguous()
    residual = residual.contiguous()
    import radiance_mxfp4 as _rm
    tiled = _rm.a_tiled_wanted(M)
    if tiled:
        q = torch.empty(((M + 15) // 16 * 16, K), dtype=torch.float8_e4m3fn, device=y.device)[:M]
    else:
        q = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=y.device)
    sc = torch.empty((M,), dtype=torch.float32, device=y.device)
    ro = torch.empty((M, K), dtype=residual.dtype, device=y.device)
    stream = torch.cuda.current_stream().cuda_stream
    _ext().launch_sandwich_rms_quant(
        y.data_ptr(), residual.data_ptr(), w_post.data_ptr(), w_pre.data_ptr(),
        q.data_ptr(), sc.data_ptr(), ro.data_ptr(), M, K, eps_post, eps_pre,
        stream, 1 if tiled else 0)
    if tiled:
        _rm.a_tiled_register(q, M, K, uses)
    return q, sc, ro


@sandwich_rms_quant.register_fake
def _(y, residual, w_post, w_pre, eps_post, eps_pre, uses=1):
    M, K = y.shape
    return (torch.empty((M, K), dtype=torch.float8_e4m3fn, device=y.device),
            torch.empty((M,), dtype=torch.float32, device=y.device),
            torch.empty((M, K), dtype=residual.dtype, device=y.device))


class _SiluMulQuant(torch.nn.Module):
    """Drop-in for the MLP's SiluAndMul: returns (q_fp8, scale) for the pq-path down_proj.
    3 fp8 codes per ~1.1M differ from the traced chain (expf vs aten sigmoid, 1 ulp); scales
    exact."""

    def forward(self, gu):
        return torch.ops.radiance.silu_mul_quant(gu)


# ---- GDN gated norm + quant (RADIANCE_GDN_NORM_QUANT=1) --------------------------------------
# RMSNormGated (per-head, norm_before_gate) + the traced per-token quant feeding out_proj, as ONE
# kernel instead of the two inductor kernels per linear-attention layer (a variance reduction and
# a normalize+gate+quant; 48 layers = 96 launches/step). Same (q, scale) contract as silu_mul_quant.
GNQ = os.environ.get("RADIANCE_GDN_NORM_QUANT", "0") == "1"


@torch.library.custom_op("radiance::gdn_norm_quant", mutates_args=())
def gdn_norm_quant(x: torch.Tensor, z: torch.Tensor, w: torch.Tensor,
                   eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    M, N = x.shape
    x = x.contiguous()                                # core_attn_out is allocated contiguous
    if z.stride(-1) != 1 or z.shape[0] != M or z.shape[1] != N:
        z = z.contiguous()
    q = torch.empty((M, N), dtype=torch.float8_e4m3fn, device=x.device)
    sc = torch.empty((M,), dtype=torch.float32, device=x.device)
    _ext().launch_gdn_norm_quant(x.data_ptr(), z.data_ptr(), z.stride(0), w.data_ptr(),
                                 q.data_ptr(), sc.data_ptr(), M, N, float(eps),
                                 torch.cuda.current_stream().cuda_stream)
    return q, sc


@gdn_norm_quant.register_fake
def _(x, z, w, eps):
    M, N = x.shape
    return (torch.empty((M, N), dtype=torch.float8_e4m3fn, device=x.device),
            torch.empty((M,), dtype=torch.float32, device=x.device))


def _gdn_output_projection(self, core_attn_out, z):
    """Drop-in for QwenGDN linear attention's _output_projection: norm+gate+quant in one launch,
    (q, scale) straight into out_proj's pq path."""
    T = core_attn_out.shape[0]
    q, sc = torch.ops.radiance.gdn_norm_quant(core_attn_out.reshape(T, -1), z.reshape(T, -1),
                                              self.norm.weight, float(self.norm.eps))
    output, _ = self.out_proj((q, sc))
    return output


def _gnq_ok(la) -> str | None:
    n = getattr(la, "norm", None)
    if n is None or getattr(la, "out_proj", None) is None:
        return "no norm/out_proj"
    if getattr(n, "group_size", None) is not None or not getattr(n, "norm_before_gate", False):
        return f"norm shape group_size={getattr(n, 'group_size', None)} before_gate={getattr(n, 'norm_before_gate', None)}"
    if getattr(n, "activation", "swish") not in ("swish", "silu"):
        return f"activation {n.activation}"
    if n.weight.dtype != torch.bfloat16 or n.weight.numel() != 128:
        return f"norm weight {n.weight.dtype} x{n.weight.numel()}"
    if not _linear_is_ours(la.out_proj) or la.out_proj.bias is not None:
        return "out_proj not ours / has bias"
    if la.out_proj.input_size_per_partition % 128:
        return f"N {la.out_proj.input_size_per_partition} not a multiple of 128"
    return None


def _stream_forward(self, hidden_states, residual, positions=None, **kwargs):
    """Patched decoder-layer forward under the fp8-stream contract. Mirrors the stock body
    (qwen3_next.py Qwen3NextDecoderLayer.forward) minus the guarded-away branches (sequence
    parallel, layer_scale), which install() proves are dead for this serve."""
    if residual is not None and self._rad_fp8_in:
        # hidden_states is the PREVIOUS layer's un-reduced down_proj output.
        q, qs, residual = torch.ops.radiance.ar_add_rms_quant(
            hidden_states, residual, self.input_layernorm.weight,
            self.input_layernorm.variance_epsilon)
        hs = (q, qs)
    else:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hs = hidden_states

    if self.layer_type == "linear_attention":
        attn_out = self.linear_attn(hidden_states=hs)
    else:
        attn_out = self.self_attn(hidden_states=hs, positions=positions)

    if self._rad_fp8_mid:
        # attn_out is this layer's un-reduced o_proj/out_proj output.
        q2, qs2, residual = torch.ops.radiance.ar_add_rms_quant(
            attn_out, residual, self.post_attention_layernorm.weight,
            self.post_attention_layernorm.variance_epsilon)
        hidden_states = self.mlp((q2, qs2))
    else:
        hidden_states, residual = self.post_attention_layernorm(attn_out, residual)
        hidden_states = self.mlp(hidden_states)
    # If this layer's down_proj was un-reduced (self is not the last layer), hidden_states is
    # a partial sum; the NEXT layer's _rad_fp8_in epilogue finishes it. Same 2-tuple contract.
    return hidden_states, residual


def _linear_is_ours(lin) -> bool:
    return (lin is not None and getattr(lin, "radiance_wref", None) is not None)


def _consumers_ok(layer) -> bool:
    """Every linear that would receive a (q, scale) tuple must be on the radiance kernel."""
    if layer.layer_type == "linear_attention":
        la = layer.linear_attn
        if not getattr(la, "_rad_merged", False):        # gdnmerge marker, set below at install
            return False
    else:
        if not _linear_is_ours(layer.self_attn.qkv_proj):
            return False
    return _linear_is_ours(layer.mlp.gate_up_proj)


def _row_parallel_tuple_forward(self, input_):
    """vLLM v0.35+ RowParallelLinear.forward without apply_flattened (which calls input_.ndim on our (q, scale) tuple)."""
    from vllm.distributed import tensor_model_parallel_all_reduce
    bias_ = None if (self.tp_rank > 0 or self.skip_bias_add) else self.bias
    output_parallel = self.quant_method.apply(self, input_, bias=bias_)
    if self.reduce_results and self.tp_size > 1:
        output = tensor_model_parallel_all_reduce(output_parallel)
    else:
        output = output_parallel
    if not self.return_bias:
        return output
    output_bias = self.bias if self.skip_bias_add else None
    return output, output_bias


def _install_silu_mul_quant(model) -> None:
    """Replace SiluAndMul with _SiluMulQuant on any SwiGLU MLP feeding a Radiance MXFP4 down_proj."""
    import types
    n_act = 0
    for m in model.modules():
        act = getattr(m, "act_fn", None)
        down = getattr(m, "down_proj", None)
        if act is None or down is None or isinstance(act, _SiluMulQuant):
            continue
        if type(act).__name__ != "SiluAndMul":
            continue
        if not _linear_is_ours(down):
            continue
        if not getattr(down, "input_is_parallel", True):
            continue
        n_part = getattr(down, "input_size_per_partition", 0)
        if n_part <= 0 or (n_part % 16) != 0 or n_part > 20480:
            continue
        m.act_fn = _SiluMulQuant()
        down.forward = types.MethodType(_row_parallel_tuple_forward, down)
        n_act += 1
    if n_act:
        _log(f"standalone silu_mul_quant installed on {n_act} SwiGLU MLP layers")


def _col_parallel_tuple_forward(self, input_):
    """vLLM v0.35+ ColumnParallelLinear.forward accepting either a Tensor or a pre-quantized (q, scale) tuple."""
    from vllm.distributed import tensor_model_parallel_all_gather
    bias = self.bias if not self.skip_bias_add else None
    output_parallel = self.quant_method.apply(self, input_, bias=bias)
    if self.gather_output and self.tp_size > 1:
        output = tensor_model_parallel_all_gather(output_parallel)
    else:
        output = output_parallel
    if not self.return_bias:
        return output
    output_bias = self.bias if self.skip_bias_add else None
    return output, output_bias


def _muse_sandwich_forward(self, positions, hidden_states, residual):
    """Fused sandwich-norm forward for MuseGlimmerDecoderLayer (103 fused sites/step, aux-tap safe)."""
    res = hidden_states
    if self._rad_sw_in:
        # `residual` carries the previous layer's pre-quantized (q_fp8, scale) tuple!
        attn_in = residual
    else:
        attn_in = self.input_layernorm(hidden_states)
    attn_out = self.self_attn(positions=positions, hidden_states=attn_in)

    q_mlp, sc_mlp, res_mid = torch.ops.radiance.sandwich_rms_quant(
        attn_out, res,
        self.post_attention_layernorm.weight,
        self.pre_feedforward_layernorm.weight,
        self.post_attention_layernorm.variance_epsilon,
        self.pre_feedforward_layernorm.variance_epsilon,
    )
    mlp_out = self.mlp((q_mlp, sc_mlp))

    if self._rad_sw_out:
        # Next layer consumes q_nxt TWICE: self_attn.qkv_proj AND self_attn.output_gate_proj -> uses=2!
        q_nxt, sc_nxt, new_h = torch.ops.radiance.sandwich_rms_quant(
            mlp_out, res_mid,
            self.post_feedforward_layernorm.weight,
            self._rad_next_in_w,
            self.post_feedforward_layernorm.variance_epsilon,
            self._rad_next_in_eps,
            2,
        )
        return new_h, (q_nxt, sc_nxt)
    new_h = res_mid + self.post_feedforward_layernorm(mlp_out)
    return new_h, res_mid


def _install_sandwich_quant(model) -> None:
    """Install fused sandwich_rms_quant on MuseGlimmerDecoderLayer (aux-tap safe, pp==1)."""
    import types
    try:
        from vllm.distributed import get_pp_group
        if get_pp_group().world_size > 1:
            _log("sandwich_quant: pp>1, skipping")
            return
    except Exception:
        return
    if not hasattr(_ext(), "launch_sandwich_rms_quant"):
        _log("sandwich_quant: launch_sandwich_rms_quant not built in radiance_mxfp4_fp8.so, skipping")
        return
    core = None
    for m in model.modules():
        layers = getattr(m, "layers", None)
        if layers is not None and len(layers) > 0 and type(layers[0]).__name__ == "MuseGlimmerDecoderLayer":
            core = m
            break
    if core is None:
        return
    layers = core.layers
    L = len(layers)
    # Verify every layer has our Radiance MXFP4 consumer linears
    for i, layer in enumerate(layers):
        attn = getattr(layer, "self_attn", None)
        mlp = getattr(layer, "mlp", None)
        if attn is None or mlp is None:
            return
        if not (_linear_is_ours(getattr(attn, "qkv_proj", None))
                and _linear_is_ours(getattr(attn, "output_gate_proj", None))
                and _linear_is_ours(getattr(mlp, "gate_up_proj", None))):
            _log(f"sandwich_quant: layer {i} consumer linear not on Radiance MXFP4, skipping")
            return
    n_mid = 0
    n_inter = 0
    for i, layer in enumerate(layers):
        layer.mlp.gate_up_proj.forward = types.MethodType(_col_parallel_tuple_forward, layer.mlp.gate_up_proj)
        layer._rad_sw_in = (i > 0)
        if i > 0:
            layer.self_attn.qkv_proj.forward = types.MethodType(_col_parallel_tuple_forward, layer.self_attn.qkv_proj)
            layer.self_attn.output_gate_proj.forward = types.MethodType(
                _col_parallel_tuple_forward, layer.self_attn.output_gate_proj)
        if i + 1 < L:
            nxt = layers[i + 1]
            layer._rad_sw_out = True
            layer._rad_next_in_w = nxt.input_layernorm.weight
            layer._rad_next_in_eps = nxt.input_layernorm.variance_epsilon
            n_inter += 1
        else:
            layer._rad_sw_out = False
        layer.forward = types.MethodType(_muse_sandwich_forward, layer)
        n_mid += 1
    _log(f"sandwich_rms_quant installed on {L} MuseGlimmer layers ({n_mid} mid + {n_inter} inter-layer sites)")


def install(model) -> None:
    if SILU_MUL_QUANT and not ENABLED:
        _install_silu_mul_quant(model)
    if SANDWICH_QUANT and not ENABLED:
        _install_sandwich_quant(model)
    if not ENABLED:
        return
    try:
        from vllm.distributed import get_pp_group, get_tensor_model_parallel_world_size
        if get_tensor_model_parallel_world_size() <= 1:
            if not ENABLED_TP1:
                _log("tp=1 and RADIANCE_FP8_STREAM_TP1=0, skipping")
                return
            # No AR to absorb; the custom op's plain arm runs the standalone epilogue kernel
            # (its all-reduce call is the identity at world size 1).
            _log("tp=1: installing the epilogue contract without an all-reduce")
        if get_pp_group().world_size > 1:
            _log("pp>1, skipping (inter-layer contract crosses pp boundary)")
            return
    except Exception as e:                              # noqa: BLE001
        _log(f"distributed introspection failed, skipping: {e!r}")
        return
    # The decoder core hides at different depths per wrapper (ForCausalLM: model.model;
    # ForConditionalGeneration: model.language_model.model). Find it structurally: the module
    # that owns BOTH the layer list and the aux-tap config is Qwen3NextModel.
    core = None
    for m in model.modules():
        if hasattr(m, "layers") and hasattr(m, "aux_hidden_state_layers"):
            core = m
            break
    if core is None:
        _log("no decoder core with .layers/.aux_hidden_state_layers found, skipping")
        return
    layers = core.layers
    if tuple(getattr(core, "aux_hidden_state_layers", ()) or ()):
        _log("aux hidden state taps are set, skipping")
        return
    # vLLM after 0.32 (models/qwen3_5/amd): with aiter's custom all-reduce on, the layer itself
    # leaves o_proj/out_proj/down_proj un-reduced and its norms absorb the all-reduce
    # (use_fused_allreduce_norm). _stream_forward does not speak that contract -- it would feed
    # the partial sums on un-reduced (wrong tokens, measured 2026-11-21). The two schemes are
    # alternatives, so decline here; serve with VLLM_ROCM_USE_AITER_CUSTOM_AR=0 for the stream.
    if any(getattr(layer, "use_fused_allreduce_norm", False) for layer in layers):
        _log("vLLM's fused all-reduce+norm is active (VLLM_ROCM_USE_AITER_CUSTOM_AR=1): "
             "fp8 stream NOT installed. Set VLLM_ROCM_USE_AITER_CUSTOM_AR=0 to use it.")
        return
    import types
    n_in = n_mid = n_down = 0
    L = len(layers)
    for i, layer in enumerate(layers):
        if getattr(layer, "layer_scale", False) or layer.use_attn_reduce_scatter_for_moe:
            _log(f"layer {i}: layer_scale/SP branch live, left stock")
            layer._rad_fp8_in = layer._rad_fp8_mid = False
            layer.forward = types.MethodType(_stream_forward, layer)
            continue
        if getattr(layer.mlp, "expert_gate", None) is not None:
            _log(f"layer {i}: mlp.expert_gate present, left stock")
            layer._rad_fp8_in = layer._rad_fp8_mid = False
            layer.forward = types.MethodType(_stream_forward, layer)
            continue
        row = (layer.linear_attn.out_proj if layer.layer_type == "linear_attention"
               else layer.self_attn.o_proj)
        cons_ok = _consumers_ok(layer)
        # mid epilogue: this layer's attention-side AR + post norm + quant into its own mlp
        mid_ok = cons_ok and _linear_is_ours(row) and row.bias is None and row.reduce_results
        if mid_ok:
            row.reduce_results = False
            layer._rad_fp8_mid = True
            n_mid += 1
        else:
            layer._rad_fp8_mid = False
        # down stream: this layer's down_proj stays partial, the NEXT layer's input epilogue
        # finishes it. Never on the last layer (model.norm and the drafter read its output).
        nxt = layers[i + 1] if i + 1 < L else None
        down = layer.mlp.down_proj
        down_ok = (nxt is not None and _linear_is_ours(down) and down.bias is None
                   and down.reduce_results and _consumers_ok(nxt)
                   and not getattr(nxt, "layer_scale", False)
                   and not nxt.use_attn_reduce_scatter_for_moe)
        if down_ok:
            down.reduce_results = False
            nxt._rad_fp8_in = True
            n_down += 1
            n_in += 1
        # activation epilogue: silu*up + quant in one kernel, independent of the AR contract --
        # any layer whose down_proj is ours can take it (the last layer included; only the
        # INPUT side of down_proj changes).
        if _linear_is_ours(layer.mlp.down_proj) and (layer.mlp.down_proj.input_size_per_partition % 8 == 0):
            layer.mlp.act_fn = _SiluMulQuant()
            n_act = getattr(install, "_n_act", 0) + 1
            install._n_act = n_act
        if GNQ and layer.layer_type == "linear_attention":
            why = _gnq_ok(layer.linear_attn)
            if why is None:
                layer.linear_attn._output_projection = types.MethodType(
                    _gdn_output_projection, layer.linear_attn)
                install._n_gnq = getattr(install, "_n_gnq", 0) + 1
            else:
                _log(f"layer {i}: gdn norm+quant left stock ({why})")
        layer.forward = types.MethodType(_stream_forward, layer)
        if not hasattr(layer, "_rad_fp8_in"):
            layer._rad_fp8_in = False
    # make sure every layer got flags (layer 0 has no upstream partial)
    for layer in layers:
        if not hasattr(layer, "_rad_fp8_in"):
            layer._rad_fp8_in = False
        if not hasattr(layer, "_rad_fp8_mid"):
            layer._rad_fp8_mid = False
    _log(f"fp8 stream installed: {n_mid} mid epilogues, {n_down} down streams, "
         f"{getattr(install, '_n_act', 0)} act epilogues, "
         f"{getattr(install, '_n_gnq', 0)} gdn norm+quant epilogues over {L} layers")
