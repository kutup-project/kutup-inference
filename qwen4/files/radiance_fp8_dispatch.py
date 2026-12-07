"""RADIANCE gfx1201 native small-M FP8 W8A16 rowwise decode GEMM dispatch.

Provides `torch.ops.radiance.fp8_rowwise_linear(x, w, w_s, bias)` so torch.compile /
CUDA-graph capture keeps a single opaque op with zero graph breaks:
  - M <= 64 (decode / spec-decode): native gfx1201 W8A16 kernel (radiance_fp8_gemm.so),
    reading raw BF16 activations (zero act-quant launch, zero act-quant error) and
    streaming FP8 weights at up to 560 GB/s (~1.6-1.9x faster than BF16, 3.5-4.6x
    faster than stock RowWiseTorchFP8ScaledMMLinearKernel).
  - M > 64 (prefill): standard per-token dynamic FP8 quant + torch._scaled_mm
    (hipBLASLt FP8-WMMA at 158-179 TF/s with pre-tuned TunableOp CSV).
"""
import os
import sys
import torch

ENABLED = os.environ.get("RADIANCE_FP8_GEMM", "1") == "1"
MAX_M = int(os.environ.get("RADIANCE_FP8_GEMM_MAX_M", "64"))

_MOD = None
if ENABLED:
    try:
        import radiance_fp8_gemm as _MOD
    except Exception as _e:
        sys.stderr.write(f"[radiance.fp8] radiance_fp8_gemm import failed ({_e!r}), disabled\n")
        _MOD = None
        ENABLED = False

_LOGGED_DECODE = False
_LOGGED_PREFILL = False


@torch.library.custom_op("radiance::fp8_rowwise_linear", mutates_args=())
def _fp8_rowwise_linear(
    x_2d: torch.Tensor,
    w: torch.Tensor,
    w_s: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    global _LOGGED_DECODE, _LOGGED_PREFILL
    M, K = int(x_2d.shape[0]), int(x_2d.shape[1])
    N = int(w.shape[1])

    # Fast native gfx1201 W8A16 decode path for M <= MAX_M
    if (
        _MOD is not None
        and 1 <= M <= MAX_M
        and bias is None
        and x_2d.dtype == torch.bfloat16
        and w.dtype == torch.float8_e4m3fn
        and w_s.dtype == torch.float32
        and (K & 63) == 0
        and w.stride(0) == 1
        and w.stride(1) == K
        and w_s.numel() == N
    ):
        x_c = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
        ws_c = w_s if w_s.is_contiguous() else w_s.contiguous()
        out = torch.empty((M, N), dtype=torch.bfloat16, device=x_2d.device)
        _MOD.w8a16_rowwise_decode(
            x_c.data_ptr(),
            w.data_ptr(),
            ws_c.data_ptr(),
            out.data_ptr(),
            M,
            N,
            K,
            torch.cuda.current_stream().cuda_stream,
        )
        if not _LOGGED_DECODE:
            _LOGGED_DECODE = True
            sys.stderr.write(
                f"[radiance.fp8] native gfx1201 W8A16 decode GEMM LIVE "
                f"(M={M}, N={N}, K={K}, max_m={MAX_M})\n"
            )
            sys.stderr.flush()
        return out

    # Prefill / fallback path: dynamic per-token FP8 quant + torch._scaled_mm
    from vllm import _custom_ops as ops

    x_q, x_s = ops.scaled_fp8_quant(x_2d, use_per_token_if_dynamic=True)
    scale_b = w_s.view(1, -1) if w_s.dim() == 1 else w_s.t()
    scale_a = x_s.view(-1, 1) if x_s.dim() == 1 else x_s
    out = torch._scaled_mm(
        x_q,
        w,
        scale_a=scale_a,
        scale_b=scale_b,
        bias=bias,
        out_dtype=torch.bfloat16,
    )
    if not _LOGGED_PREFILL and M > MAX_M:
        _LOGGED_PREFILL = True
        sys.stderr.write(
            f"[radiance.fp8] FP8 prefill scaled_mm LIVE (M={M}, N={N}, K={K})\n"
        )
        sys.stderr.flush()
    return out


@_fp8_rowwise_linear.register_fake
def _fp8_rowwise_linear_fake(
    x_2d: torch.Tensor,
    w: torch.Tensor,
    w_s: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    return x_2d.new_empty((x_2d.shape[0], w.shape[1]), dtype=torch.bfloat16)


def run_fp8_rowwise_linear(
    x_2d: torch.Tensor,
    w: torch.Tensor,
    w_s: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor | None:
    if not ENABLED or _MOD is None:
        return None
    if x_2d.dtype != torch.bfloat16 or w.dtype != torch.float8_e4m3fn:
        return None
    return torch.ops.radiance.fp8_rowwise_linear(x_2d, w, w_s, bias)
