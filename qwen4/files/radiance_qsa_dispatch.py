"""Radiance gfx1201 native exact BF16-WMMA QSA sparse paged attention dispatcher."""
from __future__ import annotations

import math
import os
import sys

import torch

ENABLED = os.environ.get("RADIANCE_QSA", "1") == "1"
INDEXER_ENABLED = os.environ.get("RADIANCE_QSA_INDEXER", "1") == "1"
MIN_M = int(os.environ.get("RADIANCE_QSA_MIN_M", "1"))

_EXT = None
if ENABLED:
    try:
        import radiance_qsa as _EXT
    except Exception as e:
        ENABLED = False
        sys.stderr.write(f"[radiance.qsa] import failed, disabled: {e!r}\n")

# Per-device split-K scratch for M <= 128 (only 2 MiB permanent per GPU!).
# splits * M <= 256 for all M <= 128:
#   M <= 16:  splits = 16  (max 256)
#   M <= 64:  splits = 4   (max 256)
#   M <= 128: splits = 2   (max 256)
#   M > 128:  splits = 1   (zero scratch!)
_SCRATCH: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
_LOGGED = False
_INDEXER_LOGGED = False


def _choose_splits(num_rows: int, topk: int) -> int:
    num_tiles = (topk + 63) // 64
    if num_tiles <= 1 or num_rows > 128:
        return 1
    if num_rows <= 16:
        target = 16
    elif num_rows <= 64:
        target = 4
    else:
        target = 2
    return min(target, num_tiles)


def _ensure_scratch(device: torch.device, num_q_heads: int) -> tuple[torch.Tensor, torch.Tensor] | None:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (dev_idx, num_q_heads)
    bufs = _SCRATCH.get(key)
    if bufs is not None:
        return bufs
    if torch.cuda.is_current_stream_capturing():
        return None
    # Max splits * num_rows <= 256
    po = torch.empty((256 * num_q_heads * 256,), dtype=torch.float32, device=device)
    pl = torch.empty((256 * num_q_heads,), dtype=torch.float32, device=device)
    bufs = (po, pl)
    _SCRATCH[key] = bufs
    return bufs


def maybe_qsa_sparse_paged_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    out: torch.Tensor,
    k_scale: float = 1.0,
    v_scale: float = 1.0,
) -> bool:
    """Run native gfx1201 exact BF16-WMMA QSA sparse paged attention if eligible; else return False."""
    global _LOGGED
    if not ENABLED or _EXT is None:
        return False
    num_rows, num_q_heads, head_dim = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    num_blocks, page_size, num_kv_heads, _ = (
        int(k_cache.shape[0]), int(k_cache.shape[1]), int(k_cache.shape[2]), int(k_cache.shape[3])
    )
    group_size = num_q_heads // num_kv_heads
    if (
        head_dim != 256
        or group_size not in (8, 16)
        or q.dtype != torch.bfloat16
        or k_cache.dtype != torch.float8_e4m3fn
        or v_cache.dtype != torch.float8_e4m3fn
        or logical_indices.dtype != torch.int32
        or block_table.dtype != torch.int32
        or token_to_req.dtype != torch.int32
        or q.stride(2) != 1
        or k_cache.stride(3) != 1
        or v_cache.stride(3) != 1
        or logical_indices.stride(1) != 1
        or block_table.stride(1) != 1
        or token_to_req.stride(0) != 1
        or out.stride(2) != 1
    ):
        return False

    # Pre-warm split-K scratch during eager warmup even if current call has splits==1
    if not torch.cuda.is_current_stream_capturing():
        _ensure_scratch(q.device, num_q_heads)

    if num_rows < MIN_M:
        return False

    topk = int(logical_indices.shape[1])
    num_splits = _choose_splits(num_rows, topk)
    if num_splits > 1:
        bufs = _ensure_scratch(q.device, num_q_heads)
        if bufs is None:
            return False
        po_ptr, pl_ptr = bufs[0].data_ptr(), bufs[1].data_ptr()
    else:
        po_ptr, pl_ptr = 0, 0

    if not _LOGGED:
        _LOGGED = True
        sys.stderr.write(
            f"[radiance.qsa] native gfx1201 exact BF16-WMMA QSA sparse paged attention LIVE "
            f"(H_q={num_q_heads}, H_kv={num_kv_heads}, D={head_dim}, MIN_M={MIN_M})\n"
        )
        sys.stderr.flush()

    _EXT.launch_qsa_sparse_fp8(
        q.data_ptr(),
        k_cache.data_ptr(),
        v_cache.data_ptr(),
        logical_indices.data_ptr(),
        block_table.data_ptr(),
        token_to_req.data_ptr(),
        po_ptr,
        pl_ptr,
        out.data_ptr(),
        int(q.stride(0)), int(q.stride(1)),
        int(k_cache.stride(0)), int(k_cache.stride(1)), int(k_cache.stride(2)),
        int(v_cache.stride(0)), int(v_cache.stride(1)), int(v_cache.stride(2)),
        int(logical_indices.stride(0)), int(block_table.stride(0)),
        int(out.stride(0)), int(out.stride(1)),
        num_rows, num_q_heads, num_kv_heads, num_blocks, int(block_table.shape[0]),
        topk, page_size, int(block_table.shape[1]), num_splits,
        torch.cuda.current_stream().cuda_stream,
        float(k_scale),
        float(v_scale),
    )
    return True


def maybe_qsa_mqa_logits_fp8(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_positions: torch.Tensor,
    sequence_lengths: torch.Tensor,
    compress_ratio: int,
    columns: int,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Run native gfx1201 FP8-WMMA QSA indexer scorer if eligible; else return None."""
    global _INDEXER_LOGGED
    if not INDEXER_ENABLED or _EXT is None or columns <= 0:
        return None
    num_rows = int(q.shape[0])
    if num_rows <= 0:
        return None
    if (
        q.dtype != torch.float8_e4m3fn
        or k_cache.dtype != torch.float8_e4m3fn
        or q.ndim != 3
        or int(q.shape[1]) != 4
        or int(q.shape[2]) != 128
        or k_cache.ndim != 4
        or int(k_cache.shape[2]) != 1
        or int(k_cache.shape[3]) != 128
        or q.stride(2) != 1
        or k_cache.stride(3) != 1
        or page_table.stride(1) != 1
        or page_table.dtype != torch.int32
        or token_to_req.dtype != torch.int32
        or query_positions.dtype not in (torch.int32, torch.int64)
        or sequence_lengths.dtype != torch.int32
        or not token_to_req.is_contiguous()
        or not query_positions.is_contiguous()
        or not sequence_lengths.is_contiguous()
    ):
        return None

    logits = torch.empty((num_rows, columns), dtype=torch.float32, device=q.device)
    visible_blocks = torch.empty((num_rows,), dtype=torch.int32, device=q.device)

    if not _INDEXER_LOGGED:
        _INDEXER_LOGGED = True
        sys.stderr.write(
            f"[radiance.qsa_indexer] native gfx1201 FP8-WMMA QSA indexer scorer LIVE "
            f"(H=4, D=128, compress_ratio={compress_ratio})\n"
        )
        sys.stderr.flush()

    _EXT.launch_qsa_mqa_logits_fp8(
        q.data_ptr(),
        k_cache.data_ptr(),
        page_table.data_ptr(),
        token_to_req.data_ptr(),
        query_positions.data_ptr(),
        sequence_lengths.data_ptr(),
        visible_blocks.data_ptr(),
        logits.data_ptr(),
        int(q.stride(0)), int(q.stride(1)),
        int(k_cache.stride(0)), int(k_cache.stride(1)),
        int(page_table.stride(0)), int(logits.stride(0)),
        num_rows, int(columns), int(k_cache.shape[0]), int(page_table.shape[0]),
        int(k_cache.shape[1]), int(page_table.shape[1]),
        int(compress_ratio), float(math.sqrt(128.0)),
        query_positions.dtype == torch.int64,
        torch.cuda.current_stream().cuda_stream,
    )
    return logits, visible_blocks
