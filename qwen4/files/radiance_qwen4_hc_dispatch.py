"""Radiance gfx1201 fused BF16-WMMA Qwen4 HyperConnection (GatedResidual) dispatcher."""
from __future__ import annotations

import os
import sys

import torch

ENABLED = os.environ.get("RADIANCE_QWEN4_HC", "1") == "1"
MAX_M = int(os.environ.get("RADIANCE_QWEN4_HC_MAX_M", "16"))

_EXT = None
if ENABLED:
    try:
        import radiance_qwen4_hc as _EXT
    except Exception as e:
        ENABLED = False
        sys.stderr.write(f"[radiance.qwen4_hc] import failed, disabled: {e!r}\n")

_SCRATCH: dict[tuple[int, int, int, int], tuple[torch.Tensor, torch.Tensor]] = {}
_LOGGED = False


def ensure_scratch(device: torch.device, HH: int, LR: int, HC: int) -> tuple[torch.Tensor, torch.Tensor] | None:
    if not ENABLED or _EXT is None:
        return None
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (dev_idx, HH, LR, HC)
    bufs = _SCRATCH.get(key)
    if bufs is not None:
        return bufs
    if torch.cuda.is_current_stream_capturing():
        return None
    xn = torch.empty((MAX_M, HH), dtype=torch.bfloat16, device=device)
    part = torch.empty((4, MAX_M, LR + HC), dtype=torch.float32, device=device)
    bufs = (xn, part)
    _SCRATCH[key] = bufs
    return bufs


def run_combine_and_mix(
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Run fused gfx1201 BF16-WMMA HC combine_and_mix if eligible; else return None."""
    global _LOGGED
    if not ENABLED or _EXT is None:
        return None
    M, HH = int(residual.shape[0]), int(residual.shape[1])
    H = HH // hc_count
    if hc_lowrank == 256 and hc_count <= 4 and (H & 15) == 0 and (HH % 256) == 0:
        ensure_scratch(residual.device, HH, hc_lowrank, hc_count)
    if M == 0 or M > MAX_M:
        return None
    if (
        residual.dtype != torch.bfloat16
        or block_output.dtype != torch.bfloat16
        or injection.dtype != torch.bfloat16
        or norm_weight.dtype != torch.bfloat16
        or w_down.dtype != torch.bfloat16
        or w_up.dtype != torch.bfloat16
        or hc_lowrank != 256
        or hc_count > 4
        or (H & 15) != 0
        or (HH % 256) != 0
        or not residual.is_contiguous()
        or not block_output.is_contiguous()
        or not injection.is_contiguous()
        or not norm_weight.is_contiguous()
        or not w_down.is_contiguous()
        or not w_up.is_contiguous()
    ):
        return None

    bufs = ensure_scratch(residual.device, HH, hc_lowrank, hc_count)
    if bufs is None:
        return None
    xn_buf, part_buf = bufs

    out = torch.empty_like(residual)
    bi = torch.empty((M, H), dtype=torch.bfloat16, device=residual.device)
    new_inj = torch.empty((M, n_inject), dtype=torch.bfloat16, device=residual.device)
    w_shared = 1 if int(norm_weight.numel()) == H else 0

    if not _LOGGED:
        _LOGGED = True
        sys.stderr.write(
            f"[radiance.qwen4_hc] native gfx1201 BF16-WMMA fused HC combine_and_mix LIVE "
            f"(H={H}, HC={hc_count}, LR={hc_lowrank}, MAX_M={MAX_M})\n"
        )
        sys.stderr.flush()

    _EXT.launch_hc_combine_and_mix(
        residual.data_ptr(),
        block_output.data_ptr(),
        injection.data_ptr(),
        norm_weight.data_ptr(),
        w_down.data_ptr(),
        w_up.data_ptr(),
        out.data_ptr(),
        bi.data_ptr(),
        new_inj.data_ptr() if n_inject > 0 else 0,
        xn_buf.data_ptr(),
        part_buf.data_ptr(),
        M, H, hc_count, hc_lowrank, n_inject, w_shared, 1,
        float(eps),
        torch.cuda.current_stream().cuda_stream,
    )
    return out, bi, new_inj


_PREFILL_LOGGED = False


def run_combine_norm_prefill(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    hc_count: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Fast native gfx1201 single-CTA-per-row combine+GemmaRMSNorm for prefill (H=2048, HC=4)."""
    global _PREFILL_LOGGED
    if not ENABLED or _EXT is None:
        return None
    M, HH = int(residual.shape[0]), int(residual.shape[1])
    if (
        M <= 0
        or hc_count != 4
        or HH != 8192
        or residual.dtype != torch.bfloat16
        or block_output.dtype != torch.bfloat16
        or injection.dtype != torch.bfloat16
        or norm_weight.dtype != torch.bfloat16
        or not residual.is_contiguous()
        or not block_output.is_contiguous()
        or not injection.is_contiguous()
        or not norm_weight.is_contiguous()
    ):
        return None
    out = torch.empty_like(residual)
    xn = torch.empty_like(residual)
    w_shared = 1 if int(norm_weight.numel()) == 2048 else 0
    if not _PREFILL_LOGGED:
        _PREFILL_LOGGED = True
        sys.stderr.write(
            "[radiance.qwen4_hc] native gfx1201 prefill combine_norm + fused silu_inj + hc_up_gate_mix LIVE (H=2048, HC=4)\n"
        )
        sys.stderr.flush()
    _EXT.launch_hc_combine_norm_prefill(
        residual.data_ptr(),
        block_output.data_ptr(),
        injection.data_ptr(),
        norm_weight.data_ptr(),
        out.data_ptr(),
        xn.data_ptr(),
        M, w_shared, float(eps),
        torch.cuda.current_stream().cuda_stream,
    )
    return out, xn


def run_silu_split_inj(
    down: torch.Tensor,
    hc_lowrank: int,
    n_inject: int,
    hc_count: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Fused _hc_silu(down[:, :LR] / HC) + contiguous injection slice in one HIP launch."""
    if not ENABLED or _EXT is None:
        return None
    M = int(down.shape[0])
    if (
        M <= 0
        or hc_lowrank != 256
        or down.dtype != torch.bfloat16
        or down.stride(1) != 1
        or n_inject < 0
        or n_inject > 16
    ):
        return None
    lowrank = torch.empty((M, hc_lowrank), dtype=torch.bfloat16, device=down.device)
    new_inj = torch.empty((M, n_inject), dtype=torch.bfloat16, device=down.device)
    _EXT.launch_hc_silu_split_inj(
        down.data_ptr(),
        lowrank.data_ptr(),
        new_inj.data_ptr() if n_inject > 0 else 0,
        int(down.stride(0)),
        M, hc_lowrank, n_inject, hc_count,
        torch.cuda.current_stream().cuda_stream,
    )
    return lowrank, new_inj
