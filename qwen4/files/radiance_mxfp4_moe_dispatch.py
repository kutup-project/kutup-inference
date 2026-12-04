"""Radiance gfx1201 native fused MXFP4 W4A16 MoE dispatcher.

Routes small-M (decode / speculative-verify, M <= RADIANCE_MXFP4_MOE_MAX_M) OCP MXFP4 SiLU MoE
calls from OCP_MXQuantizationEmulationTritonExperts directly to `radiance_mxfp4_moe.so`,
eliminating both the on-the-fly MXFP4->BF16 weight materialization and the untuned Triton BF16
MoE fallback. Pre-allocates per-device scratch buffers outside CUDA graph capture.
"""
from __future__ import annotations

import os
import sys

import torch

ENABLED = os.environ.get("RADIANCE_MXFP4_MOE", "1") == "1"
PREFILL_ENABLED = os.environ.get("RADIANCE_MXFP4_MOE_PREFILL", "1") == "1"
MAX_M = int(os.environ.get("RADIANCE_MXFP4_MOE_MAX_M", "64"))
PF_GRAPH_MAX_M = 128

_EXT = None
if ENABLED:
    try:
        import radiance_mxfp4_moe as _EXT
    except Exception as e:
        ENABLED = False
        sys.stderr.write(f"[radiance.mxfp4_moe] import failed, disabled: {e!r}\n")

# Persistent per-device scratch buffers (never allocated inside CUDA graph capture).
_SCRATCH: dict[tuple[int, int, int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_PF_SCRATCH: dict[tuple[int, int, int, int], tuple] = {}
_LOGGED = False
_PF_LOGGED = False


def ensure_prefill_scratch(device: torch.device, K: int, N: int, top_k: int, E: int):
    if not (ENABLED and PREFILL_ENABLED) or _EXT is None or not hasattr(_EXT, "launch_moe_prefill_silu"):
        return None
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (dev_idx, K, N, top_k)
    bufs = _PF_SCRATCH.get(key)
    if bufs is not None:
        return bufs
    if torch.cuda.is_current_stream_capturing():
        return None
    m_cap = PF_GRAPH_MAX_M
    max_slots = m_cap * top_k
    max_tiles = (max_slots // 32) + E
    bufs = (
        torch.empty((m_cap, K), dtype=torch.uint8, device=device),
        torch.empty((m_cap,), dtype=torch.float32, device=device),
        torch.empty((max_slots, N), dtype=torch.bfloat16, device=device),
        torch.empty((max_slots, N), dtype=torch.uint8, device=device),
        torch.empty((max_slots,), dtype=torch.float32, device=device),
        torch.empty((max_slots, K), dtype=torch.bfloat16, device=device),
        torch.empty((max_slots + 3 * max_tiles + 1,), dtype=torch.int32, device=device),
    )
    _PF_SCRATCH[key] = bufs
    return bufs


def ensure_scratch(device: torch.device, K: int, N: int, top_k: int, E: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    if not ENABLED or _EXT is None:
        return None
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (dev_idx, K, N, top_k)
    bufs = _SCRATCH.get(key)
    if bufs is not None:
        return bufs
    if torch.cuda.is_current_stream_capturing():
        return None
    max_slots = MAX_M * top_k
    max_u = min(max_slots, E)
    inter = torch.empty((max_slots, N), dtype=torch.bfloat16, device=device)
    accum = torch.zeros((MAX_M, K), dtype=torch.float32, device=device)
    ws_i32 = torch.empty((max_u + max_u + 1 + max_slots + 1,), dtype=torch.int32, device=device)
    bufs = (inter, accum, ws_i32)
    _SCRATCH[key] = bufs
    return bufs


def maybe_apply_mxfp4_moe(
    output: torch.Tensor,
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w1_scale: torch.Tensor | None,
    w2_scale: torch.Tensor | None,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    apply_router_weight_on_input: bool,
) -> bool:
    """Run native gfx1201 fused MXFP4 MoE (W4A16 decode M<=64, W4A8 FP8-WMMA prefill M>64)."""
    global _LOGGED, _PF_LOGGED
    if not ENABLED or _EXT is None:
        return False
    if w1_scale is None or w2_scale is None:
        return False
    M, K = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    if M == 0:
        return False
    E = int(w1.shape[0])
    N = int(w1.shape[1]) // 2
    top_k = int(topk_ids.shape[1])
    if E <= 512 and (K & 31) == 0 and (N & 31) == 0:
        ensure_scratch(hidden_states.device, K, N, top_k, E)
        if (K & 63) == 0 and (N & 63) == 0:
            ensure_prefill_scratch(hidden_states.device, K, N, top_k, E)
    if (
        hidden_states.dtype != torch.bfloat16
        or output.dtype != torch.bfloat16
        or topk_weights.dtype != torch.float32
        or topk_ids.dtype not in (torch.int32, torch.int64)
    ):
        return False
    if E > 512 or (K & 31) != 0 or (N & 31) != 0:
        return False
    if (
        w1.shape != (E, 2 * N, K // 2)
        or w1_scale.shape != (E, 2 * N, K // 32)
        or w2.shape != (E, K, N // 2)
        or w2_scale.shape != (E, K, N // 32)
    ):
        return False
    if not (
        hidden_states.is_contiguous()
        and output.is_contiguous()
        and w1.is_contiguous()
        and w1_scale.is_contiguous()
        and w2.is_contiguous()
        and w2_scale.is_contiguous()
        and topk_ids.is_contiguous()
        and topk_weights.is_contiguous()
    ):
        return False

    if M > MAX_M:
        if not (PREFILL_ENABLED and hasattr(_EXT, "launch_moe_prefill_silu")
                and (K & 63) == 0 and (N & 63) == 0):
            return False
        if M <= PF_GRAPH_MAX_M:
            pbufs = ensure_prefill_scratch(hidden_states.device, K, N, top_k, E)
            if pbufs is None:
                return False
            x_fp8, x_sc, inter_bf, inter_fp8, inter_sc, out_slots, ws_i32 = pbufs
        else:
            if torch.cuda.is_current_stream_capturing():
                return False
            dev = hidden_states.device
            total_slots = M * top_k
            max_tiles = (total_slots // 32) + E
            x_fp8 = torch.empty((M, K), dtype=torch.uint8, device=dev)
            x_sc = torch.empty((M,), dtype=torch.float32, device=dev)
            inter_bf = torch.empty((total_slots, N), dtype=torch.bfloat16, device=dev)
            inter_fp8 = torch.empty((total_slots, N), dtype=torch.uint8, device=dev)
            inter_sc = torch.empty((total_slots,), dtype=torch.float32, device=dev)
            out_slots = torch.empty((total_slots, K), dtype=torch.bfloat16, device=dev)
            ws_i32 = torch.empty((total_slots + 3 * max_tiles + 1,), dtype=torch.int32, device=dev)

        if not _PF_LOGGED:
            _PF_LOGGED = True
            sys.stderr.write(
                f"[radiance.mxfp4_moe] native gfx1201 fused MXFP4 W4A8 FP8-WMMA prefill MoE LIVE "
                f"(E={E}, K={K}, N={N}, top_k={top_k}, M>{MAX_M})\n"
            )
            sys.stderr.flush()

        _EXT.launch_moe_prefill_silu(
            hidden_states.data_ptr(),
            w1.data_ptr(),
            w1_scale.data_ptr(),
            w2.data_ptr(),
            w2_scale.data_ptr(),
            topk_ids.data_ptr(),
            topk_weights.data_ptr(),
            output.data_ptr(),
            x_fp8.data_ptr(),
            x_sc.data_ptr(),
            inter_bf.data_ptr(),
            inter_fp8.data_ptr(),
            inter_sc.data_ptr(),
            out_slots.data_ptr(),
            ws_i32.data_ptr(),
            M, K, N, E, top_k,
            1 if apply_router_weight_on_input else 0,
            1 if topk_ids.dtype == torch.int64 else 0,
            torch.cuda.current_stream().cuda_stream,
        )
        return True

    bufs = ensure_scratch(hidden_states.device, K, N, top_k, E)
    if bufs is None:
        return False
    inter, accum, ws_i32 = bufs

    if not _LOGGED:
        _LOGGED = True
        sys.stderr.write(
            f"[radiance.mxfp4_moe] native gfx1201 fused MXFP4 W4A16 MoE LIVE "
            f"(E={E}, K={K}, N={N}, top_k={top_k}, MAX_M={MAX_M})\n"
        )
        sys.stderr.flush()

    _EXT.launch_moe_silu(
        hidden_states.data_ptr(),
        w1.data_ptr(),
        w1_scale.data_ptr(),
        w2.data_ptr(),
        w2_scale.data_ptr(),
        topk_ids.data_ptr(),
        topk_weights.data_ptr(),
        output.data_ptr(),
        inter.data_ptr(),
        accum.data_ptr(),
        ws_i32.data_ptr(),
        M, K, N, E, top_k,
        1 if apply_router_weight_on_input else 0,
        1 if topk_ids.dtype == torch.int64 else 0,
        torch.cuda.current_stream().cuda_stream,
    )
    return True
