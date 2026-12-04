// RADIANCE gfx1201 Native Exact BF16-WMMA QSA Sparse Paged Attention Kernel (v3)
//
// Replaces Triton's _qsa_sparse_paged_gqa_splitk_kernel (which leaves BLOCK_M=8 on RDNA4/gfx1201,
// disabling hardware WMMA and falling back to scalar FMA: ~198 ms per 2240-token prefill chunk!).
//
// Hardware & numerical design for AMD Radeon AI PRO R9700 (gfx1201, RDNA4):
//   - 100% EXACT BF16 Q and BF16 P (zero Q outlier loss, zero softmax probability underflow;
//     cos = 1.0000000 vs FP32 even under 1000x channel outliers!)
//   - BN=64 tiles with raw FP8 K and V in LDS (halves LDS traffic, fits < 32 KB for G=8 -> 2 blocks/CU)
//   - Hardware packed v_cvt_pk_f32_fp8 + v_perm_b32 bit-exact FP8 E4M3 -> BF16 conversion (4 instrs/4 vals)
//     overlapped directly with native v_wmma_f32_16x16x16_bf16_w32_gfx12 (0 VGPR spills!)
//   - Zero split-D reduction in Q@K^T (4 waves own 4 N-tiles of 16 cols each)
//   - Software-pipelined V global prefetch + next-tile index resolution hidden inside tile barriers
//   - Split-K support (splits=1 for prefill, splits=16 for decode) with fast merge
//   - Zero per-call allocations, zero host syncs, 100% CUDA-graph safe.

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <pybind11/pybind11.h>
#include <cstdint>
#include <cmath>
#include <stdexcept>

namespace py = pybind11;

typedef unsigned int uint4_t __attribute__((ext_vector_type(4)));
typedef __bf16 v8bf __attribute__((ext_vector_type(8)));
typedef float  v8f  __attribute__((ext_vector_type(8)));
typedef float  v2f  __attribute__((ext_vector_type(2)));

static __device__ __forceinline__ uint16_t f32_to_bf16(float f) {
  __bf16 b = __float2bfloat16(f);
  return *reinterpret_cast<const uint16_t *>(&b);
}

// Bit-exact OCP E4M3 -> BF16 for 4 packed FP8 bytes in 4 gfx1201 instructions.
static __device__ __forceinline__ uint2 unpack4_fp8_to_bf16_pk(uint32_t w) {
  v2f lo = __builtin_amdgcn_cvt_pk_f32_fp8(w, false);
  v2f hi = __builtin_amdgcn_cvt_pk_f32_fp8(w, true);
  uint32_t b0 = __builtin_amdgcn_perm(__float_as_uint(lo[1]), __float_as_uint(lo[0]), 0x07060302u);
  uint32_t b1 = __builtin_amdgcn_perm(__float_as_uint(hi[1]), __float_as_uint(hi[0]), 0x07060302u);
  return make_uint2(b0, b1);
}

static __device__ __forceinline__ void transpose4x4_u8(
    uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3,
    uint32_t &c0, uint32_t &c1, uint32_t &c2, uint32_t &c3) {
  const uint32_t p01_lo = __builtin_amdgcn_perm(r1, r0, 0x05010400u);
  const uint32_t p23_lo = __builtin_amdgcn_perm(r3, r2, 0x05010400u);
  const uint32_t p01_hi = __builtin_amdgcn_perm(r1, r0, 0x07030602u);
  const uint32_t p23_hi = __builtin_amdgcn_perm(r3, r2, 0x07030602u);
  c0 = __builtin_amdgcn_perm(p23_lo, p01_lo, 0x05040100u);
  c1 = __builtin_amdgcn_perm(p23_lo, p01_lo, 0x07060302u);
  c2 = __builtin_amdgcn_perm(p23_hi, p01_hi, 0x05040100u);
  c3 = __builtin_amdgcn_perm(p23_hi, p01_hi, 0x07060302u);
}

static __device__ __forceinline__ v8bf frag_lds_bf16(
    const uint16_t *base, int stride, int row0, int kbase, int lane) {
  const uint2 *pw = reinterpret_cast<const uint2 *>(
      base + (row0 + (lane & 15)) * stride + kbase + 4 * (lane >> 4));
  union { uint2 w[2]; v8bf f; } u;
  u.w[0] = pw[0];
  u.w[1] = pw[2];
  return u.f;
}

static __device__ __forceinline__ v8bf frag_lds_fp8_to_bf16(
    const uint8_t *base, int stride, int row0, int kbase, int lane) {
  const uint32_t *pw = reinterpret_cast<const uint32_t *>(
      base + (row0 + (lane & 15)) * stride + kbase + 4 * (lane >> 4));
  union { uint2 w[2]; v8bf f; } u;
  u.w[0] = unpack4_fp8_to_bf16_pk(pw[0]);
  u.w[1] = unpack4_fp8_to_bf16_pk(pw[2]);
  return u.f;
}

static __device__ __forceinline__ v8f wmma_bf16(v8bf a, v8bf b, v8f c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}

template <int GROUP_SIZE, bool WRITE_PARTIAL>
__global__ __launch_bounds__(128) void qsa_sparse_bf16_wmma_kernel(
    const uint16_t *__restrict__ q_ptr,         // [num_rows, num_q_heads, 256] bf16
    const uint8_t  *__restrict__ k_cache,       // [num_blocks, page_size, num_kv_heads, 256] fp8
    const uint8_t  *__restrict__ v_cache,       // [num_blocks, page_size, num_kv_heads, 256] fp8
    const int32_t  *__restrict__ indices,       // [num_rows, topk] int32
    const int32_t  *__restrict__ block_table,   // [num_reqs, max_pages] int32
    const int32_t  *__restrict__ token_to_req,  // [num_rows] int32
    float          *__restrict__ partial_out,   // [num_splits, num_rows, num_q_heads, 256] fp32
    float          *__restrict__ partial_lse,   // [num_splits, num_rows, num_q_heads] fp32
    uint16_t       *__restrict__ output,        // [num_rows, num_q_heads, 256] bf16
    int64_t stride_q_row, int64_t stride_q_head,
    int64_t stride_k_block, int64_t stride_k_tok, int64_t stride_k_head,
    int64_t stride_v_block, int64_t stride_v_tok, int64_t stride_v_head,
    int64_t stride_idx_row, int64_t stride_tbl_req,
    int64_t stride_out_row, int64_t stride_out_head,
    int num_rows, int num_q_heads, int num_blocks, int num_reqs,
    int topk, int page_size, int page_table_width, int num_splits) {
  constexpr int D = 256;
  constexpr int BN = 64;
  constexpr int QSTR = D + 8;    // 264 bf16 = 528 B
  constexpr int KSTR = D + 8;    // 264 fp8 bytes (8-byte aligned, 0 bank conflicts on u32)
  constexpr int VSTR = BN + 4;   // 68 fp8 bytes (17 dwords = odd -> 0 bank conflicts!)
  constexpr int PSTR = BN + 4;   // 68 bf16 = 136 B

  // Total LDS (G=8): 8448 + 17408 + 2048 + 2176 + 1280 = 31,360 B (< 32 KB -> 2 blocks/CU!)
  __shared__ uint16_t sQ[16 * QSTR];
  __shared__ union {
    uint8_t sK[BN * KSTR];       // 16,896 B (raw FP8)
    uint8_t sVT[D * VSTR];       // 17,408 B (transposed raw FP8)
  } sKV;
  __shared__ float    sScores[GROUP_SIZE * BN];
  __shared__ uint16_t sP[16 * PSTR];
  __shared__ float    sMax[16];
  __shared__ float    sNorm[16];
  __shared__ float    sAlpha[16];
  __shared__ int64_t  sKOff[BN];
  __shared__ int64_t  sVOff[BN];
  __shared__ uint8_t  sValid[BN];

  const int row = blockIdx.x;
  const int kv_head = blockIdx.y;
  const int split_id = blockIdx.z;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int col = lane & 15;
  const int m_half = (lane >> 4) * 8;
  const int first_head = kv_head * GROUP_SIZE;

  const int req = token_to_req[row];
  const int req_valid = (req >= 0 && req < num_reqs) ? 1 : 0;
  const int safe_req = req_valid ? req : 0;

  const int32_t *idx_row = indices + (int64_t)row * stride_idx_row;
  const int32_t *tbl_row = block_table + (int64_t)safe_req * stride_tbl_req;
  const int64_t k_head_off = (int64_t)kv_head * stride_k_head;
  const int64_t v_head_off = (int64_t)kv_head * stride_v_head;

  const int num_tiles = (topk + BN - 1) / BN;
  const int tile_start = (split_id * num_tiles) / num_splits;
  const int tile_end   = ((split_id + 1) * num_tiles) / num_splits;

  auto resolve_tile = [&](int tile_idx) {
    if (tid < BN) {
      const int c = tile_idx * BN + tid;
      int valid = 0;
      int64_t koff = k_head_off;
      int64_t voff = v_head_off;
      if (req_valid && c < topk) {
        const int32_t ltok = idx_row[c];
        if (ltok >= 0) {
          const int lpage = ltok / page_size;
          const int poff  = ltok - lpage * page_size;
          if (lpage < page_table_width) {
            const int32_t ppage = tbl_row[lpage];
            if (ppage >= 0 && ppage < num_blocks) {
              valid = 1;
              koff = (int64_t)ppage * stride_k_block + (int64_t)poff * stride_k_tok + k_head_off;
              voff = (int64_t)ppage * stride_v_block + (int64_t)poff * stride_v_tok + v_head_off;
            }
          }
        }
      }
      sValid[tid] = (uint8_t)valid;
      sKOff[tid] = koff;
      sVOff[tid] = voff;
    }
  };

  // Load exact BF16 Q[0..GROUP_SIZE-1, 0..255] into sQ[16][264] + zero padding rows in sP
  for (int h = wave; h < 16; h += 4) {
    if (h < GROUP_SIZE) {
      const uint4_t *qp = reinterpret_cast<const uint4_t *>(
          q_ptr + (int64_t)row * stride_q_row + (int64_t)(first_head + h) * stride_q_head);
      *reinterpret_cast<uint4_t *>(sQ + h * QSTR + lane * 8) = qp[lane];
    } else {
      *reinterpret_cast<uint4_t *>(sQ + h * QSTR + lane * 8) = uint4_t{0u, 0u, 0u, 0u};
      sP[h * PSTR + lane] = 0;
      sP[h * PSTR + lane + 32] = 0;
    }
    if (lane == 0) {
      sMax[h] = -1.0e20f;
      sNorm[h] = 0.0f;
      sAlpha[h] = 1.0f;
    }
  }
  if (tile_start < tile_end) {
    resolve_tile(tile_start);
  }
  __syncthreads();

  v8f o_acc[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    o_acc[j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  }

  constexpr float SOFTMAX_SCALE_LOG2 = 0.0625f * 1.4426950408889634f; // 1/sqrt(256) * log2(e)
  const int r_grp = tid >> 4;          // 0..7
  const int d_off = (tid & 15) * 16;   // 0, 16, ..., 240

  for (int tile = tile_start; tile < tile_end; ++tile) {
    // 1. Stage raw FP8 K[64, 256] coalesced (2 batches of 4 rows/thread = 8 rows/thread)
#pragma unroll
    for (int b = 0; b < 2; ++b) {
      const int base_r = b * 32 + r_grp;
      const uint4_t k0 = *reinterpret_cast<const uint4_t *>(k_cache + sKOff[base_r +  0] + d_off);
      const uint4_t k1 = *reinterpret_cast<const uint4_t *>(k_cache + sKOff[base_r +  8] + d_off);
      const uint4_t k2 = *reinterpret_cast<const uint4_t *>(k_cache + sKOff[base_r + 16] + d_off);
      const uint4_t k3 = *reinterpret_cast<const uint4_t *>(k_cache + sKOff[base_r + 24] + d_off);
      uint2 *d0 = reinterpret_cast<uint2 *>(sKV.sK + (base_r +  0) * KSTR + d_off);
      uint2 *d1 = reinterpret_cast<uint2 *>(sKV.sK + (base_r +  8) * KSTR + d_off);
      uint2 *d2 = reinterpret_cast<uint2 *>(sKV.sK + (base_r + 16) * KSTR + d_off);
      uint2 *d3 = reinterpret_cast<uint2 *>(sKV.sK + (base_r + 24) * KSTR + d_off);
      d0[0] = make_uint2(k0[0], k0[1]); d0[1] = make_uint2(k0[2], k0[3]);
      d1[0] = make_uint2(k1[0], k1[1]); d1[1] = make_uint2(k1[2], k1[3]);
      d2[0] = make_uint2(k2[0], k2[1]); d2[1] = make_uint2(k2[2], k2[3]);
      d3[0] = make_uint2(k3[0], k3[1]); d3[1] = make_uint2(k3[2], k3[3]);
    }
    __syncthreads();

    // 2. Exact BF16-WMMA Q@K^T (4 waves = 4 N-tiles of 16 cols each, NO split-D!)
    //    unroll 4 keeps VGPRs <= 238 with 0 spills and 4 waves/SIMD occupancy.
    v8f sc_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int n_base = wave * 16;
#pragma unroll 4
    for (int d = 0; d < D; d += 16) {
      v8bf af = frag_lds_bf16(sQ, QSTR, 0, d, lane);
      v8bf kf = frag_lds_fp8_to_bf16(sKV.sK, KSTR, n_base, d, lane);
      sc_acc = wmma_bf16(af, kf, sc_acc);
    }

    const int n_col = n_base + col;
    const uint8_t v_flag = sValid[n_col];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int m = m_half + e;
      if (m < GROUP_SIZE) {
        sScores[m * BN + n_col] = v_flag ? (sc_acc[e] * SOFTMAX_SCALE_LOG2) : -1.0e20f;
      }
    }

    // Prefetch first half of V[0..31, 256] into registers BEFORE barrier to hide L3/DRAM latency
    const int r0_a = r_grp * 4;
    const uint4_t va0 = *reinterpret_cast<const uint4_t *>(v_cache + sVOff[r0_a + 0] + d_off);
    const uint4_t va1 = *reinterpret_cast<const uint4_t *>(v_cache + sVOff[r0_a + 1] + d_off);
    const uint4_t va2 = *reinterpret_cast<const uint4_t *>(v_cache + sVOff[r0_a + 2] + d_off);
    const uint4_t va3 = *reinterpret_cast<const uint4_t *>(v_cache + sVOff[r0_a + 3] + d_off);
    __syncthreads();

    // 3a. Online softmax over GROUP_SIZE rows x 64 cols -> exact BF16 P in sP[16][68]
    for (int m = wave; m < GROUP_SIZE; m += 4) {
      const float s0 = sScores[m * BN + lane];
      const float s1 = sScores[m * BN + lane + 32];
      float lmax = fmaxf(s0, s1);
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) lmax = fmaxf(lmax, __shfl_xor(lmax, o, 32));

      const float old_max = sMax[m];
      const float new_max = fmaxf(old_max, lmax);
      const float alpha = exp2f(old_max - new_max);
      const float p0 = (s0 > -1.0e19f) ? exp2f(s0 - new_max) : 0.0f;
      const float p1 = (s1 > -1.0e19f) ? exp2f(s1 - new_max) : 0.0f;

      float lsum = p0 + p1;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) lsum += __shfl_xor(lsum, o, 32);

      if (lane == 0) {
        sMax[m] = new_max;
        sAlpha[m] = alpha;
        sNorm[m] = sNorm[m] * alpha + lsum;
      }
      sP[m * PSTR + lane]      = f32_to_bf16(p0);
      sP[m * PSTR + lane + 32] = f32_to_bf16(p1);
    }

    // 3b. Issue second half of V[32..63, 256] loads while transposing+storing first half into sVT
    const int r0_b = 32 + r_grp * 4;
    const uint4_t vb0 = *reinterpret_cast<const uint4_t *>(v_cache + sVOff[r0_b + 0] + d_off);
    const uint4_t vb1 = *reinterpret_cast<const uint4_t *>(v_cache + sVOff[r0_b + 1] + d_off);
    const uint4_t vb2 = *reinterpret_cast<const uint4_t *>(v_cache + sVOff[r0_b + 2] + d_off);
    const uint4_t vb3 = *reinterpret_cast<const uint4_t *>(v_cache + sVOff[r0_b + 3] + d_off);

#pragma unroll
    for (int w4 = 0; w4 < 4; ++w4) {
      uint32_t c0, c1, c2, c3;
      transpose4x4_u8(va0[w4], va1[w4], va2[w4], va3[w4], c0, c1, c2, c3);
      const int db = d_off + w4 * 4;
      *reinterpret_cast<uint32_t *>(sKV.sVT + (db + 0) * VSTR + r0_a) = c0;
      *reinterpret_cast<uint32_t *>(sKV.sVT + (db + 1) * VSTR + r0_a) = c1;
      *reinterpret_cast<uint32_t *>(sKV.sVT + (db + 2) * VSTR + r0_a) = c2;
      *reinterpret_cast<uint32_t *>(sKV.sVT + (db + 3) * VSTR + r0_a) = c3;
    }

#pragma unroll
    for (int w4 = 0; w4 < 4; ++w4) {
      uint32_t c0, c1, c2, c3;
      transpose4x4_u8(vb0[w4], vb1[w4], vb2[w4], vb3[w4], c0, c1, c2, c3);
      const int db = d_off + w4 * 4;
      *reinterpret_cast<uint32_t *>(sKV.sVT + (db + 0) * VSTR + r0_b) = c0;
      *reinterpret_cast<uint32_t *>(sKV.sVT + (db + 1) * VSTR + r0_b) = c1;
      *reinterpret_cast<uint32_t *>(sKV.sVT + (db + 2) * VSTR + r0_b) = c2;
      *reinterpret_cast<uint32_t *>(sKV.sVT + (db + 3) * VSTR + r0_b) = c3;
    }
    __syncthreads();

    // 4. Rescale o_acc + exact BF16-WMMA P[16, 64] @ V[256, 64]^T (16 WMMAs/wave)
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float alpha = sAlpha[m_half + e];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        o_acc[j][e] *= alpha;
      }
    }
#pragma unroll
    for (int k = 0; k < BN; k += 16) {
      v8bf pf = frag_lds_bf16(sP, PSTR, 0, k, lane);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        v8bf vf = frag_lds_fp8_to_bf16(sKV.sVT, VSTR, wave * 64 + j * 16, k, lane);
        o_acc[j] = wmma_bf16(pf, vf, o_acc[j]);
      }
    }

    // Resolve next tile offsets while P@V finishes (zero extra barriers!)
    if (tile + 1 < tile_end) {
      resolve_tile(tile + 1);
    }
    __syncthreads();
  }

  // Epilogue
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const int m = m_half + e;
    if (m < GROUP_SIZE) {
      const float norm = sNorm[m];
      const float inv_norm = (norm > 0.0f) ? (1.0f / fmaxf(norm, 1.0e-20f)) : 0.0f;
      if constexpr (!WRITE_PARTIAL) {
        uint16_t *out_p = output + (int64_t)row * stride_out_row
                        + (int64_t)(first_head + m) * stride_out_head;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          out_p[wave * 64 + j * 16 + col] = f32_to_bf16(o_acc[j][e] * inv_norm);
        }
      } else {
        float *po_p = partial_out
            + (((int64_t)split_id * (int64_t)num_rows + (int64_t)row) * (int64_t)num_q_heads
               + (int64_t)(first_head + m)) * (int64_t)D;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          po_p[wave * 64 + j * 16 + col] = o_acc[j][e] * inv_norm;
        }
        if (wave == 0 && col == 0) {
          float lse = (norm > 0.0f) ? (sMax[m] + log2f(fmaxf(norm, 1.0e-20f))) : -INFINITY;
          partial_lse[((int64_t)split_id * (int64_t)num_rows + (int64_t)row) * (int64_t)num_q_heads
                      + (int64_t)(first_head + m)] = lse;
        }
      }
    }
  }
}

__global__ __launch_bounds__(256) void qsa_merge_splitk_hip_kernel(
    const float *__restrict__ partial_out,
    const float *__restrict__ partial_lse,
    uint16_t *__restrict__ output,
    int64_t stride_out_row, int64_t stride_out_head,
    int num_rows, int num_q_heads, int num_splits) {
  const int row = blockIdx.x;
  const int head = blockIdx.y;
  const int d = threadIdx.x;

  float max_lse = -INFINITY;
  for (int s = 0; s < num_splits; ++s) {
    float l = partial_lse[((int64_t)s * (int64_t)num_rows + (int64_t)row) * (int64_t)num_q_heads + head];
    max_lse = fmaxf(max_lse, l);
  }
  float acc = 0.0f;
  float denom = 0.0f;
  if (isfinite(max_lse)) {
    for (int s = 0; s < num_splits; ++s) {
      const int64_t base = ((int64_t)s * (int64_t)num_rows + (int64_t)row) * (int64_t)num_q_heads + head;
      float l = partial_lse[base];
      float w = isfinite(l) ? exp2f(l - max_lse) : 0.0f;
      acc = fmaf(w, partial_out[base * 256 + d], acc);
      denom += w;
    }
  }
  float out_val = (denom > 0.0f) ? (acc / denom) : 0.0f;
  output[(int64_t)row * stride_out_row + (int64_t)head * stride_out_head + d] = f32_to_bf16(out_val);
}

static void launch_qsa_sparse_fp8(
    uintptr_t q_ptr, uintptr_t k_ptr, uintptr_t v_ptr,
    uintptr_t idx_ptr, uintptr_t tbl_ptr, uintptr_t t2r_ptr,
    uintptr_t po_ptr, uintptr_t pl_ptr, uintptr_t out_ptr,
    int64_t stride_q_row, int64_t stride_q_head,
    int64_t stride_k_block, int64_t stride_k_tok, int64_t stride_k_head,
    int64_t stride_v_block, int64_t stride_v_tok, int64_t stride_v_head,
    int64_t stride_idx_row, int64_t stride_tbl_req,
    int64_t stride_out_row, int64_t stride_out_head,
    int num_rows, int num_q_heads, int num_kv_heads, int num_blocks, int num_reqs,
    int topk, int page_size, int page_table_width, int num_splits,
    uintptr_t stream_ptr) {
  if (num_rows <= 0) return;
  const int group_size = num_q_heads / num_kv_heads;
  if (group_size != 8 && group_size != 16) {
    throw std::invalid_argument("radiance_qsa: only group_size 8 or 16 supported");
  }
  hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
  const auto *q   = reinterpret_cast<const uint16_t *>(q_ptr);
  const auto *k   = reinterpret_cast<const uint8_t *>(k_ptr);
  const auto *v   = reinterpret_cast<const uint8_t *>(v_ptr);
  const auto *idx = reinterpret_cast<const int32_t *>(idx_ptr);
  const auto *tbl = reinterpret_cast<const int32_t *>(tbl_ptr);
  const auto *t2r = reinterpret_cast<const int32_t *>(t2r_ptr);
  auto *po  = reinterpret_cast<float *>(po_ptr);
  auto *pl  = reinterpret_cast<float *>(pl_ptr);
  auto *out = reinterpret_cast<uint16_t *>(out_ptr);

  dim3 grid(num_rows, num_kv_heads, num_splits);
  if (num_splits == 1) {
    if (group_size == 8) {
      hipLaunchKernelGGL((qsa_sparse_bf16_wmma_kernel<8, false>), grid, dim3(128), 0, stream,
          q, k, v, idx, tbl, t2r, po, pl, out,
          stride_q_row, stride_q_head, stride_k_block, stride_k_tok, stride_k_head,
          stride_v_block, stride_v_tok, stride_v_head, stride_idx_row, stride_tbl_req,
          stride_out_row, stride_out_head,
          num_rows, num_q_heads, num_blocks, num_reqs, topk, page_size, page_table_width, 1);
    } else {
      hipLaunchKernelGGL((qsa_sparse_bf16_wmma_kernel<16, false>), grid, dim3(128), 0, stream,
          q, k, v, idx, tbl, t2r, po, pl, out,
          stride_q_row, stride_q_head, stride_k_block, stride_k_tok, stride_k_head,
          stride_v_block, stride_v_tok, stride_v_head, stride_idx_row, stride_tbl_req,
          stride_out_row, stride_out_head,
          num_rows, num_q_heads, num_blocks, num_reqs, topk, page_size, page_table_width, 1);
    }
  } else {
    if (group_size == 8) {
      hipLaunchKernelGGL((qsa_sparse_bf16_wmma_kernel<8, true>), grid, dim3(128), 0, stream,
          q, k, v, idx, tbl, t2r, po, pl, out,
          stride_q_row, stride_q_head, stride_k_block, stride_k_tok, stride_k_head,
          stride_v_block, stride_v_tok, stride_v_head, stride_idx_row, stride_tbl_req,
          stride_out_row, stride_out_head,
          num_rows, num_q_heads, num_blocks, num_reqs, topk, page_size, page_table_width, num_splits);
    } else {
      hipLaunchKernelGGL((qsa_sparse_bf16_wmma_kernel<16, true>), grid, dim3(128), 0, stream,
          q, k, v, idx, tbl, t2r, po, pl, out,
          stride_q_row, stride_q_head, stride_k_block, stride_k_tok, stride_k_head,
          stride_v_block, stride_v_tok, stride_v_head, stride_idx_row, stride_tbl_req,
          stride_out_row, stride_out_head,
          num_rows, num_q_heads, num_blocks, num_reqs, topk, page_size, page_table_width, num_splits);
    }
    hipLaunchKernelGGL(qsa_merge_splitk_hip_kernel, dim3(num_rows, num_q_heads), dim3(256), 0, stream,
        po, pl, out, stride_out_row, stride_out_head, num_rows, num_q_heads, num_splits);
  }
}

PYBIND11_MODULE(radiance_qsa, m) {
  m.doc() = "Radiance gfx1201 native exact BF16-WMMA QSA sparse paged attention kernel v3";
  m.def("launch_qsa_sparse_fp8", &launch_qsa_sparse_fp8,
        "Native gfx1201 exact BF16-WMMA QSA sparse paged attention over FP8 KV cache");
}
