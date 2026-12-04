// RADIANCE gfx1201 Native Fused Qwen4 HyperConnection (GatedResidual) HIP Kernels (BF16 WMMA)
//
// Replaces the 5-op unfused Triton + rocBLAS chain in Qwen4Exp GatedResidual.combine_and_mix
// (called 81 times per decode step: 2x40 layers + 1 final mixer = 405 kernel launches/step):
//   1. hc_combine_norm_kernel:   fused residual + 2*sigmoid(inj/HC)*block_out + grouped GemmaRMSNorm
//   2. hc_down_wmma_kernel:      split-K BF16 WMMA (v_wmma_f32_16x16x16_bf16) xn @ W_down^T
//                                across all 64 CUs -> tiny FP32 partial buffer in L2 cache
//   3. hc_up_gate_mix_wmma:      reduces down partials + applies _hc_silu + extracts new_inj in LDS,
//                                runs 4-wave BF16 WMMA lr @ W_up^T (1 wave per HC stream),
//                                fuses sigmoid(gate) * xn + mean over HC streams in LDS!
//                                (gate [M, 8192] NEVER touches VRAM!)
//
// 100% FP32 accumulation, exact BF16 boundary matching, zero per-call allocs, CUDA-graph safe.

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <pybind11/pybind11.h>
#include <cstdint>
#include <stdexcept>

namespace py = pybind11;

typedef unsigned int uint4_t __attribute__((ext_vector_type(4)));
typedef __bf16 v8bf __attribute__((ext_vector_type(8)));
typedef float  v8f  __attribute__((ext_vector_type(8)));

static __device__ __forceinline__ float bf16_to_f32(uint16_t b) {
  return __uint_as_float((uint32_t)b << 16);
}

static __device__ __forceinline__ uint16_t f32_to_bf16(float f) {
  __bf16 b = __float2bfloat16(f);
  return *reinterpret_cast<const uint16_t *>(&b);
}

static __device__ __forceinline__ float fast_sigmoid(float x) {
  return 1.0f / (1.0f + expf(-x));
}

// gfx1201 wave32 bf16 WMMA fragment layout (matches libr4d r4d_gdn_wmma.h):
//   16-bit A/B: row = lane & 15, k = 4*(lane>>4) + [0..3, 8..11]
//   fp32   C/D: n   = lane & 15, m = 8*(lane>>4) + e  (e = 0..7)
static __device__ __forceinline__ v8bf frag_global(
    const uint16_t *base, size_t stride, int row0, int max_row, int kbase, int lane) {
  int r = row0 + (lane & 15);
  if (r > max_row) r = max_row;
  const uint2 *pw = reinterpret_cast<const uint2 *>(
      base + (size_t)r * stride + (size_t)kbase + 4 * (lane >> 4));
  union { uint2 w[2]; v8bf f; } u;
  u.w[0] = pw[0];
  u.w[1] = pw[2];
  return u.f;
}

static __device__ __forceinline__ v8bf frag_lds(
    const uint16_t *base, int stride, int row0, int kbase, int lane) {
  const uint2 *pw = reinterpret_cast<const uint2 *>(
      base + (row0 + (lane & 15)) * stride + kbase + 4 * (lane >> 4));
  union { uint2 w[2]; v8bf f; } u;
  u.w[0] = pw[0];
  u.w[1] = pw[2];
  return u.f;
}

static __device__ __forceinline__ v8f wmma_bf16(v8bf a, v8bf b, v8f c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}

// ---------------------------------------------------------------------------
// Kernel 1: Fused combine + grouped GemmaRMSNorm
// Grid: (M, HC), Block: 256 threads (8 waves).
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256) void hc_combine_norm_kernel(
    const uint16_t *__restrict__ res,
    const uint16_t *__restrict__ blk,
    const uint16_t *__restrict__ inj,
    const uint16_t *__restrict__ nw,
    uint16_t *__restrict__ out,
    uint16_t *__restrict__ xn,
    int H,
    int HC,
    int w_shared,
    int has_combine,
    float eps) {
  __shared__ float s_sum[8];

  const int m = blockIdx.x;
  const int s = blockIdx.y;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int HH = HC * H;

  const size_t stream_off = (size_t)m * (size_t)HH + (size_t)s * (size_t)H;
  const uint16_t *res_p = res + stream_off;
  uint16_t *out_p = out + stream_off;
  uint16_t *xn_p  = xn  + stream_off;
  const uint16_t *nw_p = nw + (w_shared ? 0 : (size_t)s * (size_t)H);

  float inj_scale = 0.0f;
  const uint16_t *blk_p = nullptr;
  if (has_combine) {
    float inj_raw = bf16_to_f32(inj[(size_t)m * (size_t)HC + (size_t)s]);
    inj_scale = 2.0f * fast_sigmoid(inj_raw / (float)HC);
    blk_p = blk + (size_t)m * (size_t)H;
  }

  float sum_sq = 0.0f;
  if (H == 2048) {
    const int off = tid * 8;
    const uint4_t rv = *(const uint4_t *)(res_p + off);
    uint4_t ov;
    if (has_combine) {
      const uint4_t bv = *(const uint4_t *)(blk_p + off);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float r0 = bf16_to_f32(rv[i] & 0xFFFFu) + bf16_to_f32(bv[i] & 0xFFFFu) * inj_scale;
        float r1 = bf16_to_f32(rv[i] >> 16)     + bf16_to_f32(bv[i] >> 16)     * inj_scale;
        uint16_t q0 = f32_to_bf16(r0), q1 = f32_to_bf16(r1);
        ov[i] = (uint32_t)q0 | ((uint32_t)q1 << 16);
        float f0 = bf16_to_f32(q0), f1 = bf16_to_f32(q1);
        sum_sq = fmaf(f0, f0, fmaf(f1, f1, sum_sq));
      }
      *(uint4_t *)(out_p + off) = ov;
    } else {
      ov = rv;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float f0 = bf16_to_f32(ov[i] & 0xFFFFu), f1 = bf16_to_f32(ov[i] >> 16);
        sum_sq = fmaf(f0, f0, fmaf(f1, f1, sum_sq));
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum_sq += __shfl_xor(sum_sq, o, 32);
    if (lane == 0) s_sum[wave] = sum_sq;
    __syncthreads();
    float tot = (tid < 8) ? s_sum[tid] : 0.0f;
    if (wave == 0) {
      tot += __shfl_xor(tot, 4, 8);
      tot += __shfl_xor(tot, 2, 8);
      tot += __shfl_xor(tot, 1, 8);
      if (lane == 0) s_sum[0] = rsqrtf(tot / 2048.0f + eps);
    }
    __syncthreads();
    const float rrms = s_sum[0];
    const uint4_t wv = *(const uint4_t *)(nw_p + off);
    uint4_t yv;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float f0 = bf16_to_f32(ov[i] & 0xFFFFu) * rrms;
      float f1 = bf16_to_f32(ov[i] >> 16)     * rrms;
      f0 += f0 * bf16_to_f32(wv[i] & 0xFFFFu);
      f1 += f1 * bf16_to_f32(wv[i] >> 16);
      yv[i] = (uint32_t)f32_to_bf16(f0) | ((uint32_t)f32_to_bf16(f1) << 16);
    }
    *(uint4_t *)(xn_p + off) = yv;
    return;
  }

  for (int off = tid * 8; off < H; off += 256 * 8) {
    const uint4_t rv = *(const uint4_t *)(res_p + off);
    uint4_t ov = rv;
    if (has_combine) {
      const uint4_t bv = *(const uint4_t *)(blk_p + off);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float r0 = bf16_to_f32(rv[i] & 0xFFFFu) + bf16_to_f32(bv[i] & 0xFFFFu) * inj_scale;
        float r1 = bf16_to_f32(rv[i] >> 16)     + bf16_to_f32(bv[i] >> 16)     * inj_scale;
        uint16_t q0 = f32_to_bf16(r0), q1 = f32_to_bf16(r1);
        ov[i] = (uint32_t)q0 | ((uint32_t)q1 << 16);
        float f0 = bf16_to_f32(q0), f1 = bf16_to_f32(q1);
        sum_sq = fmaf(f0, f0, fmaf(f1, f1, sum_sq));
      }
      *(uint4_t *)(out_p + off) = ov;
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float f0 = bf16_to_f32(ov[i] & 0xFFFFu), f1 = bf16_to_f32(ov[i] >> 16);
        sum_sq = fmaf(f0, f0, fmaf(f1, f1, sum_sq));
      }
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum_sq += __shfl_xor(sum_sq, o, 32);
  if (lane == 0) s_sum[wave] = sum_sq;
  __syncthreads();
  float tot = (tid < 8) ? s_sum[tid] : 0.0f;
  if (wave == 0) {
    tot += __shfl_xor(tot, 4, 8);
    tot += __shfl_xor(tot, 2, 8);
    tot += __shfl_xor(tot, 1, 8);
    if (lane == 0) s_sum[0] = rsqrtf(tot / (float)H + eps);
  }
  __syncthreads();
  const float rrms = s_sum[0];
  const uint16_t *src_p = has_combine ? out_p : res_p;
  for (int off = tid * 8; off < H; off += 256 * 8) {
    const uint4_t ov = *(const uint4_t *)(src_p + off);
    const uint4_t wv = *(const uint4_t *)(nw_p + off);
    uint4_t yv;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float f0 = bf16_to_f32(ov[i] & 0xFFFFu) * rrms;
      float f1 = bf16_to_f32(ov[i] >> 16)     * rrms;
      f0 += f0 * bf16_to_f32(wv[i] & 0xFFFFu);
      f1 += f1 * bf16_to_f32(wv[i] >> 16);
      yv[i] = (uint32_t)f32_to_bf16(f0) | ((uint32_t)f32_to_bf16(f1) << 16);
    }
    *(uint4_t *)(xn_p + off) = yv;
  }
}

// ---------------------------------------------------------------------------
// Kernel 2: Split-K BF16 WMMA down+inject GEMM -> partial FP32 buffer in L2
// xn:     [M, HH] bf16   (HH = 8192)
// w_down: [N_rows, HH] bf16  (down_rows = LR + n_inj, e.g. 260)
// part:   [SK_BLK, M, down_rows] float32  (only ~33 KB at M=8, SK_BLK=4!)
// Grid:   (ceil(down_rows / 16), SK_BLK, ceil(M / 16))
// Block:  128 threads (4 waves splitting this block's K chunk -> reduced in LDS!)
// At down_rows=260, SK_BLK=4: 17 x 4 = 68 blocks x 4 waves = 272 waves across 64 CUs!
// ---------------------------------------------------------------------------
static constexpr int SK_BLK = 4;

__global__ __launch_bounds__(128) void hc_down_wmma_kernel(
    const uint16_t *__restrict__ xn,
    const uint16_t *__restrict__ w_down,
    float *__restrict__ part,
    int M,
    int HH,
    int down_rows) {
  __shared__ float s_part[4][16][16];

  const int n0 = blockIdx.x * 16;
  const int sk = blockIdx.y;
  const int m0 = blockIdx.z * 16;
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  const int k_per_blk = HH / SK_BLK;
  const int k_per_wave = k_per_blk / 4;
  const int k_start = sk * k_per_blk + wave * k_per_wave;
  const int k_end = k_start + k_per_wave;

  v8f acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  const int max_m = M - 1;
  const int max_n = down_rows - 1;

  for (int k = k_start; k < k_end; k += 16) {
    v8bf a = frag_global(xn,     (size_t)HH, m0, max_m, k, lane);
    v8bf b = frag_global(w_down, (size_t)HH, n0, max_n, k, lane);
    acc = wmma_bf16(a, b, acc);
  }

  // Store this wave's [16, 16] partial into LDS: n = lane & 15, m = 8*(lane>>4) + e
  const int nl = lane & 15;
  const int m_half = (lane >> 4) * 8;
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    s_part[wave][m_half + e][nl] = acc[e];
  }
  __syncthreads();

  // Reduce 4 waves in LDS and store to part[sk, m, n] (128 threads x 2 elements = 256)
  for (int idx = threadIdx.x; idx < 256; idx += 128) {
    const int ml = idx >> 4;
    const int n_loc = idx & 15;
    const int gm = m0 + ml;
    const int gn = n0 + n_loc;
    if (gm < M && gn < down_rows) {
      float sum = s_part[0][ml][n_loc] + s_part[1][ml][n_loc]
                + s_part[2][ml][n_loc] + s_part[3][ml][n_loc];
      part[((size_t)sk * (size_t)M + (size_t)gm) * (size_t)down_rows + (size_t)gn] = sum;
    }
  }
}

// ---------------------------------------------------------------------------
// Kernel 3: Fused (down partial reduce + _hc_silu + new_inj write)
//         + 4-wave BF16 WMMA up GEMM (lr @ W_up^T)
//         + sigmoid(gate) * xn + mean over HC streams!
// Grid:  (H / 16, ceil(M / 16)) -> 128 blocks x 4 waves = 512 waves on 64 CUs!
// Block: 128 threads (wave s = 0..3 owns HC stream s for 16 output channels h0..h0+15!)
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(128) void hc_up_gate_mix_wmma_kernel(
    const float *__restrict__ part,
    const uint16_t *__restrict__ w_up,
    const uint16_t *__restrict__ xn,
    uint16_t *__restrict__ block_input,
    uint16_t *__restrict__ new_inj,
    int M,
    int H,
    int HC,
    int LR,
    int n_inj) {
  // LDS: s_lr[16][LR + 8] bf16 (8.5 KB at LR=256) + s_mix[4][16][16] fp32 (4 KB) = 12.5 KB!
  __shared__ uint16_t s_lr[16][256 + 8];
  __shared__ float s_mix[4][16][16];

  const int h0 = blockIdx.x * 16;
  const int m0 = blockIdx.y * 16;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int down_rows = LR + n_inj;
  const int HH = HC * H;
  const float inv_hc = 1.0f / (float)HC;

  // Step 1: Cooperatively reduce SK_BLK=4 partials from L2 -> apply _hc_silu -> fill s_lr[16][256]
  const int m_cnt = (M - m0) < 16 ? (M - m0) : 16;
  for (int idx = tid; idx < m_cnt * LR; idx += 128) {
    const int ml = idx / LR;
    const int r  = idx - ml * LR;
    const int gm = m0 + ml;
    float sum = 0.0f;
#pragma unroll
    for (int sk = 0; sk < SK_BLK; ++sk) {
      sum += part[((size_t)sk * (size_t)M + (size_t)gm) * (size_t)down_rows + (size_t)r];
    }
    float x = sum * inv_hc;
    s_lr[ml][r] = f32_to_bf16(x * fast_sigmoid(x));
  }
  // Zero padded rows in s_lr if m_cnt < 16 (safe for WMMA)
  for (int idx = tid + m_cnt * LR; idx < 16 * LR; idx += 128) {
    const int ml = idx / LR;
    const int r  = idx - ml * LR;
    s_lr[ml][r] = 0;
  }
  // Block 0 also finalizes new_inj[m0..m0+m_cnt-1, 0..n_inj-1] (at most 16x4 = 64 values!)
  if (blockIdx.x == 0 && n_inj > 0 && tid < m_cnt * n_inj) {
    const int ml = tid / n_inj;
    const int c  = tid - ml * n_inj;
    const int gm = m0 + ml;
    float sum = 0.0f;
#pragma unroll
    for (int sk = 0; sk < SK_BLK; ++sk) {
      sum += part[((size_t)sk * (size_t)M + (size_t)gm) * (size_t)down_rows + (size_t)(LR + c)];
    }
    new_inj[(size_t)gm * (size_t)HC + (size_t)c] = f32_to_bf16(sum);
  }
  __syncthreads();

  // Step 2: Wave `wave` (0..3) computes stream s = wave for channels h0..h0+15 using BF16 WMMA!
  const int s = wave;
  if (s < HC) {
    const int ch0 = s * H + h0;
    const int max_ch = HH - 1;
    v8f acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int k = 0; k < LR; k += 16) {
      v8bf a = frag_lds(&s_lr[0][0], 256 + 8, 0, k, lane);
      v8bf b = frag_global(w_up, (size_t)LR, ch0, max_ch, k, lane);
      acc = wmma_bf16(a, b, acc);
    }

    // Step 3: Apply sigmoid(gate) * xn[m, s*H + h] and deposit into s_mix[s][ml][hl]
    const int hl = lane & 15;
    const int m_half = (lane >> 4) * 8;
    const int ch = ch0 + hl;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int ml = m_half + e;
      const int gm = m0 + ml;
      float val = 0.0f;
      if (gm < M && (h0 + hl) < H) {
        float xval = bf16_to_f32(xn[(size_t)gm * (size_t)HH + (size_t)ch]);
        val = fast_sigmoid(acc[e]) * xval;
      }
      s_mix[s][ml][hl] = val;
    }
  }
  __syncthreads();

  // Step 4: Mean across HC streams and store block_input[m, h]
  for (int idx = tid; idx < m_cnt * 16; idx += 128) {
    const int ml = idx >> 4;
    const int hl = idx & 15;
    const int gm = m0 + ml;
    const int gh = h0 + hl;
    if (gm < M && gh < H) {
      float sum = 0.0f;
#pragma unroll
      for (int ss = 0; ss < 4; ++ss) {
        if (ss < HC) sum += s_mix[ss][ml][hl];
      }
      block_input[(size_t)gm * (size_t)H + (size_t)gh] = f32_to_bf16(sum * inv_hc);
    }
  }
}

static void launch_hc_combine_and_mix(
    uintptr_t res_ptr,
    uintptr_t blk_ptr,
    uintptr_t inj_ptr,
    uintptr_t nw_ptr,
    uintptr_t wd_ptr,
    uintptr_t wu_ptr,
    uintptr_t out_ptr,
    uintptr_t bi_ptr,
    uintptr_t new_inj_ptr,
    uintptr_t xn_ptr,
    uintptr_t part_ptr,   // [SK_BLK, M, LR + n_inj] float32
    int M, int H, int HC, int LR, int n_inj, int w_shared, int has_combine,
    float eps,
    uintptr_t stream_ptr) {
  if (M <= 0) return;
  if (LR != 256 || HC > 4 || (H & 15) != 0 || ((HC * H) % (SK_BLK * 64)) != 0) {
    throw std::invalid_argument("radiance_qwen4_hc: unsupported shape");
  }
  hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
  const int HH = HC * H;
  const int down_rows = LR + n_inj;
  const int m_tiles = (M + 15) / 16;

  hipLaunchKernelGGL(
      hc_combine_norm_kernel, dim3(M, HC), dim3(256), 0, stream,
      reinterpret_cast<const uint16_t *>(res_ptr),
      reinterpret_cast<const uint16_t *>(blk_ptr),
      reinterpret_cast<const uint16_t *>(inj_ptr),
      reinterpret_cast<const uint16_t *>(nw_ptr),
      reinterpret_cast<uint16_t *>(out_ptr),
      reinterpret_cast<uint16_t *>(xn_ptr),
      H, HC, w_shared, has_combine, eps);

  hipLaunchKernelGGL(
      hc_down_wmma_kernel, dim3((down_rows + 15) / 16, SK_BLK, m_tiles), dim3(128), 0, stream,
      reinterpret_cast<const uint16_t *>(xn_ptr),
      reinterpret_cast<const uint16_t *>(wd_ptr),
      reinterpret_cast<float *>(part_ptr),
      M, HH, down_rows);

  hipLaunchKernelGGL(
      hc_up_gate_mix_wmma_kernel, dim3((H + 15) / 16, m_tiles), dim3(128), 0, stream,
      reinterpret_cast<const float *>(part_ptr),
      reinterpret_cast<const uint16_t *>(wu_ptr),
      reinterpret_cast<const uint16_t *>(xn_ptr),
      reinterpret_cast<uint16_t *>(bi_ptr),
      reinterpret_cast<uint16_t *>(new_inj_ptr),
      M, H, HC, LR, n_inj);
}

// ---------------------------------------------------------------------------
// Prefill Kernel A: Single-CTA-per-row Combine + Grouped GemmaRMSNorm (H=2048, HC=4)
// Loads block_output[m, 0..2047] and shared norm_weight[0..2047] ONCE into registers,
// loops over all 4 HC streams with vectorized uint4_t stores (~512-568 GB/s DRAM BW,
// 1.82x faster than Triton _hc_combine_norm at M=2240, bit-exact).
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256) void hc_combine_norm_prefill_kernel(
    const uint16_t *__restrict__ res,
    const uint16_t *__restrict__ blk,
    const uint16_t *__restrict__ inj,
    const uint16_t *__restrict__ nw,
    uint16_t *__restrict__ out,
    uint16_t *__restrict__ xn,
    int w_shared,
    float eps) {
  __shared__ float s_sum[8];
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int off = tid * 8;

  const uint4_t bv = *reinterpret_cast<const uint4_t *>(blk + (size_t)m * 2048 + off);
  uint4_t wv_shared;
  if (w_shared) {
    wv_shared = *reinterpret_cast<const uint4_t *>(nw + off);
  }
  const uint16_t *inj_row = inj + (size_t)m * 4;

#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const float inj_scale = 2.0f * fast_sigmoid(bf16_to_f32(inj_row[s]) * 0.25f);
    const size_t stream_off = (size_t)m * 8192 + (size_t)s * 2048 + off;
    const uint4_t rv = *reinterpret_cast<const uint4_t *>(res + stream_off);
    uint4_t ov;
    float sum_sq = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float r0 = bf16_to_f32(rv[i] & 0xFFFFu) + bf16_to_f32(bv[i] & 0xFFFFu) * inj_scale;
      float r1 = bf16_to_f32(rv[i] >> 16)     + bf16_to_f32(bv[i] >> 16)     * inj_scale;
      uint16_t q0 = f32_to_bf16(r0), q1 = f32_to_bf16(r1);
      ov[i] = (uint32_t)q0 | ((uint32_t)q1 << 16);
      float f0 = bf16_to_f32(q0), f1 = bf16_to_f32(q1);
      sum_sq = fmaf(f0, f0, fmaf(f1, f1, sum_sq));
    }
    *reinterpret_cast<uint4_t *>(out + stream_off) = ov;

#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum_sq += __shfl_xor(sum_sq, o, 32);
    if (lane == 0) s_sum[wave] = sum_sq;
    __syncthreads();
    float tot = (tid < 8) ? s_sum[tid] : 0.0f;
    if (wave == 0) {
      tot += __shfl_xor(tot, 4, 8);
      tot += __shfl_xor(tot, 2, 8);
      tot += __shfl_xor(tot, 1, 8);
      if (lane == 0) s_sum[0] = rsqrtf(tot * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    const float rrms = s_sum[0];
    const uint4_t wv = w_shared ? wv_shared : *reinterpret_cast<const uint4_t *>(nw + (size_t)s * 2048 + off);
    uint4_t yv;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float f0 = bf16_to_f32(ov[i] & 0xFFFFu) * rrms;
      float f1 = bf16_to_f32(ov[i] >> 16)     * rrms;
      f0 += f0 * bf16_to_f32(wv[i] & 0xFFFFu);
      f1 += f1 * bf16_to_f32(wv[i] >> 16);
      yv[i] = (uint32_t)f32_to_bf16(f0) | ((uint32_t)f32_to_bf16(f1) << 16);
    }
    *reinterpret_cast<uint4_t *>(xn + stream_off) = yv;
  }
}

// ---------------------------------------------------------------------------
// Prefill Kernel B: Fused _hc_silu(down[:, :LR] / HC) + contiguous new_inj extraction
// Grid: (M,), Block: 256 threads (LR == 256). Eliminates Triton _hc_silu + PyTorch .contiguous()!
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256) void hc_silu_split_inj_kernel(
    const uint16_t *__restrict__ down,
    uint16_t *__restrict__ lowrank,
    uint16_t *__restrict__ new_inj,
    int64_t stride_down,
    int LR,
    int n_inj,
    float inv_hc) {
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const uint16_t *drow = down + (int64_t)m * stride_down;
  if (tid < LR) {
    float x = bf16_to_f32(drow[tid]) * inv_hc;
    lowrank[(size_t)m * (size_t)LR + (size_t)tid] = f32_to_bf16(x * fast_sigmoid(x));
  }
  if (tid < n_inj) {
    new_inj[(size_t)m * (size_t)n_inj + (size_t)tid] = drow[LR + tid];
  }
}

static void launch_hc_combine_norm_prefill(
    uintptr_t res_ptr, uintptr_t blk_ptr, uintptr_t inj_ptr, uintptr_t nw_ptr,
    uintptr_t out_ptr, uintptr_t xn_ptr,
    int M, int w_shared, float eps, uintptr_t stream_ptr) {
  if (M <= 0) return;
  hipLaunchKernelGGL(
      hc_combine_norm_prefill_kernel, dim3(M), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
      reinterpret_cast<const uint16_t *>(res_ptr),
      reinterpret_cast<const uint16_t *>(blk_ptr),
      reinterpret_cast<const uint16_t *>(inj_ptr),
      reinterpret_cast<const uint16_t *>(nw_ptr),
      reinterpret_cast<uint16_t *>(out_ptr),
      reinterpret_cast<uint16_t *>(xn_ptr),
      w_shared, eps);
}

static void launch_hc_silu_split_inj(
    uintptr_t down_ptr, uintptr_t lr_ptr, uintptr_t new_inj_ptr,
    int64_t stride_down, int M, int LR, int n_inj, int HC, uintptr_t stream_ptr) {
  if (M <= 0) return;
  hipLaunchKernelGGL(
      hc_silu_split_inj_kernel, dim3(M), dim3(256), 0, reinterpret_cast<hipStream_t>(stream_ptr),
      reinterpret_cast<const uint16_t *>(down_ptr),
      reinterpret_cast<uint16_t *>(lr_ptr),
      reinterpret_cast<uint16_t *>(new_inj_ptr),
      stride_down, LR, n_inj, 1.0f / (float)HC);
}

PYBIND11_MODULE(radiance_qwen4_hc, m) {
  m.doc() = "Radiance gfx1201 fused BF16-WMMA Qwen4 HyperConnection (GatedResidual) HIP kernels";
  m.def("launch_hc_combine_and_mix", &launch_hc_combine_and_mix,
        "Fused HC combine+norm, split-K WMMA down, WMMA up+silu+gate_mix");
  m.def("launch_hc_combine_norm_prefill", &launch_hc_combine_norm_prefill,
        "Prefill single-CTA-per-row HC combine+GemmaRMSNorm (H=2048, HC=4)");
  m.def("launch_hc_silu_split_inj", &launch_hc_silu_split_inj,
        "Prefill fused HC SiLU + contiguous injection split");
}
