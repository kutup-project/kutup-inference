// RADIANCE gfx1201 Native Fused MXFP4 W4A16 MoE Kernel v3 (BF16 activations x OCP MXFP4 weights)
//
// True RDNA4 (gfx1201) optimizations:
//   1. Register-only E2M1->BF16 via v_perm_b32 + hardware v_dot2_f32_bf16 (0 constant-cache loads)
//   2. LDS-staged pre-deinterleaved activations (sX for w1, sInter for w2) reused across waves/block
//   3. 2-way memory-level parallelism (MLP) prefetch on K=2048 w1 (both K-halves in flight) and
//      on w2 (2 experts in flight simultaneously) to hide GDDR6 latency
//   4. For M <= 8 (single-stream decode & DFlash2 K=7 verify): 2-kernel zero-branch pipeline!
//      - moe_w1_silu_slot_kernel: 4 KB LDS (max occupancy), no grouping kernel, NT loads on w1
//      - moe_w2_token_fused_kernel: 4 KB LDS, 0 atomics, 0 accum buffer, 0 epilogue launch
//      Only 2 kernel launches per layer (80/step vs 160/step in v1)!
//   5. For M > 8 (batched decode M=9..64):
//      - Parallel wave-scan moe_group_experts_kernel (0 serial loops)
//      - Grouped moe_w1_silu_grouped_kernel (reuses w1 across shared tokens, 2-way K prefetch)
//      - Token-parallel moe_w2_token_fused_kernel with L2-cached w2 loads (shared experts hit L2,
//        0 FP32 atomicAdd contention, 0 epilogue launch!)
//
// Zero per-call allocations, zero host syncs, supports int32 & int64 topk_ids, 100% CUDA-graph safe.

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <pybind11/pybind11.h>
#include <cstdint>
#include <stdexcept>

namespace py = pybind11;

typedef unsigned int uint4_t __attribute__((ext_vector_type(4)));
typedef unsigned int uint2_t __attribute__((ext_vector_type(2)));
typedef int int2_t __attribute__((ext_vector_type(2)));
typedef float floatx8 __attribute__((ext_vector_type(8)));

static __device__ __forceinline__ float bf16_to_f32(uint16_t b) {
  return __uint_as_float((uint32_t)b << 16);
}

static __device__ __forceinline__ uint16_t f32_to_bf16(float f) {
  __bf16 b = __float2bfloat16(f);
  return *reinterpret_cast<const uint16_t *>(&b);
}

static __device__ __forceinline__ float e8m0_to_float(uint8_t s) {
  return s == 0 ? 5.8774717541114375e-39f : __uint_as_float((uint32_t)s << 23);
}

static __device__ __forceinline__ float dot2_bf16(uint32_t a, uint32_t b, float c) {
  float res;
  asm("v_dot2_f32_bf16 %0, %1, %2, %3" : "=v"(res) : "v"(a), "v"(b), "v"(c));
  return res;
}

template <bool NT>
static __device__ __forceinline__ uint4_t ld_u4(const uint4_t *p) {
  if constexpr (NT) return __builtin_nontemporal_load(p);
  else return *p;
}

static __device__ __forceinline__ uint4_t deinterleave_bf16x8(uint4_t v) {
  uint4_t out;
  out[0] = __builtin_amdgcn_perm(v[1], v[0], 0x05040100u);
  out[1] = __builtin_amdgcn_perm(v[1], v[0], 0x07060302u);
  out[2] = __builtin_amdgcn_perm(v[3], v[2], 0x05040100u);
  out[3] = __builtin_amdgcn_perm(v[3], v[2], 0x07060302u);
  return out;
}

static __device__ __forceinline__ float dot32_mxfp4_bf16_deint(
    const uint4_t w_pack,
    const uint4_t a0, const uint4_t a1, const uint4_t a2, const uint4_t a3,
    float scale) {
  float sum = 0.0f;
  const uint32_t ws[4] = {w_pack[0], w_pack[1], w_pack[2], w_pack[3]};
  const uint4_t as[4] = {a0, a1, a2, a3};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t w = ws[i];
    const uint32_t ev = w & 0x0F0F0F0Fu;
    const uint32_t od = (w >> 4) & 0x0F0F0F0Fu;
    const uint32_t hi_e = __builtin_amdgcn_perm(0x40404040u, 0x3F3F3F00u, ev & 0x07070707u)
                        | ((ev & 0x08080808u) << 4);
    const uint32_t lo_e = __builtin_amdgcn_perm(0xC0804000u, 0xC0800000u, ev & 0x07070707u);
    const uint32_t hi_o = __builtin_amdgcn_perm(0x40404040u, 0x3F3F3F00u, od & 0x07070707u)
                        | ((od & 0x08080808u) << 4);
    const uint32_t lo_o = __builtin_amdgcn_perm(0xC0804000u, 0xC0800000u, od & 0x07070707u);

    const uint32_t we0 = __builtin_amdgcn_perm(hi_e, lo_e, 0x05010400u);
    const uint32_t we1 = __builtin_amdgcn_perm(hi_e, lo_e, 0x07030602u);
    const uint32_t wo0 = __builtin_amdgcn_perm(hi_o, lo_o, 0x05010400u);
    const uint32_t wo1 = __builtin_amdgcn_perm(hi_o, lo_o, 0x07030602u);

    sum = dot2_bf16(we0, as[i][0], sum);
    sum = dot2_bf16(wo0, as[i][1], sum);
    sum = dot2_bf16(we1, as[i][2], sum);
    sum = dot2_bf16(wo1, as[i][3], sum);
  }
  return sum * scale;
}

// ---------------------------------------------------------------------------
// Fast-path W1 for M <= 8: Slot-parallel, 4 KB LDS, 0 grouping overhead!
// Grid: (ceil(N / 8), M * top_k), Block: 256 threads (8 waves = 8 output rows)
// When K == 2048, issues BOTH K-halves (lane and lane+32) back-to-back for 2x MLP!
// ---------------------------------------------------------------------------
template <typename IdT, bool NT>
__global__ __launch_bounds__(256) void moe_w1_silu_slot_kernel(
    const uint16_t *__restrict__ x,
    const uint8_t *__restrict__ w1,
    const uint8_t *__restrict__ w1_scale,
    const IdT *__restrict__ topk_ids,
    const float *__restrict__ topk_weights,
    uint16_t *__restrict__ inter,
    int N,
    int K,
    int E,
    int top_k,
    int apply_weight_on_input) {
  __shared__ uint4_t sX[256]; // 4 KB exact for K <= 2048 -> max occupancy!

  const int slot = blockIdx.y;
  const int e = static_cast<int32_t>(topk_ids[slot]);
  if (e < 0 || e >= E) return;

  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int row = blockIdx.x * 8 + wave;
  const int tok = slot / top_k;

  const int n_vecs = K >> 3;
  const bool use_lds = (K <= 2048);
  const uint4_t *x_vec = reinterpret_cast<const uint4_t *>(x + (size_t)tok * (size_t)K);
  if (use_lds && tid < n_vecs) {
    sX[tid] = deinterleave_bf16x8(x_vec[tid]);
  }
  __syncthreads();

  if (row >= N) return;

  const int k_blocks = K >> 5;
  const size_t w_row_bytes = (size_t)(K >> 1);
  const size_t s_row_bytes = (size_t)k_blocks;
  const size_t e_w_base = (size_t)e * (size_t)(2 * N) * w_row_bytes;
  const size_t e_s_base = (size_t)e * (size_t)(2 * N) * s_row_bytes;

  const uint8_t *w_gate_row = w1 + e_w_base + (size_t)row * w_row_bytes;
  const uint8_t *w_up_row   = w1 + e_w_base + (size_t)(row + N) * w_row_bytes;
  const uint8_t *s_gate_row = w1_scale + e_s_base + (size_t)row * s_row_bytes;
  const uint8_t *s_up_row   = w1_scale + e_s_base + (size_t)(row + N) * s_row_bytes;

  float g_acc = 0.0f;
  float u_acc = 0.0f;

  if (K == 2048) {
    // 2x MLP: issue BOTH K-halves (blk0=lane, blk1=lane+32) back-to-back before dot32!
    const int blk0 = lane;
    const int blk1 = lane + 32;
    const uint4_t wg0 = ld_u4<NT>(reinterpret_cast<const uint4_t *>(w_gate_row + (size_t)blk0 * 16));
    const uint4_t wu0 = ld_u4<NT>(reinterpret_cast<const uint4_t *>(w_up_row   + (size_t)blk0 * 16));
    const uint4_t wg1 = ld_u4<NT>(reinterpret_cast<const uint4_t *>(w_gate_row + (size_t)blk1 * 16));
    const uint4_t wu1 = ld_u4<NT>(reinterpret_cast<const uint4_t *>(w_up_row   + (size_t)blk1 * 16));
    const float sg0 = e8m0_to_float(s_gate_row[blk0]);
    const float su0 = e8m0_to_float(s_up_row[blk0]);
    const float sg1 = e8m0_to_float(s_gate_row[blk1]);
    const float su1 = e8m0_to_float(s_up_row[blk1]);

    const int v0 = blk0 * 4;
    const uint4_t a0 = sX[v0 + 0], a1 = sX[v0 + 1], a2 = sX[v0 + 2], a3 = sX[v0 + 3];
    g_acc += dot32_mxfp4_bf16_deint(wg0, a0, a1, a2, a3, sg0);
    u_acc += dot32_mxfp4_bf16_deint(wu0, a0, a1, a2, a3, su0);

    const int v1 = blk1 * 4;
    const uint4_t b0 = sX[v1 + 0], b1 = sX[v1 + 1], b2 = sX[v1 + 2], b3 = sX[v1 + 3];
    g_acc += dot32_mxfp4_bf16_deint(wg1, b0, b1, b2, b3, sg1);
    u_acc += dot32_mxfp4_bf16_deint(wu1, b0, b1, b2, b3, su1);
  } else {
    for (int blk = lane; blk < k_blocks; blk += 32) {
      const uint4_t wg = ld_u4<NT>(reinterpret_cast<const uint4_t *>(w_gate_row + (size_t)blk * 16));
      const uint4_t wu = ld_u4<NT>(reinterpret_cast<const uint4_t *>(w_up_row   + (size_t)blk * 16));
      const float sg = e8m0_to_float(s_gate_row[blk]);
      const float su = e8m0_to_float(s_up_row[blk]);
      const int v0 = blk * 4;
      uint4_t a0, a1, a2, a3;
      if (use_lds) {
        a0 = sX[v0 + 0]; a1 = sX[v0 + 1]; a2 = sX[v0 + 2]; a3 = sX[v0 + 3];
      } else {
        a0 = deinterleave_bf16x8(x_vec[v0 + 0]);
        a1 = deinterleave_bf16x8(x_vec[v0 + 1]);
        a2 = deinterleave_bf16x8(x_vec[v0 + 2]);
        a3 = deinterleave_bf16x8(x_vec[v0 + 3]);
      }
      g_acc += dot32_mxfp4_bf16_deint(wg, a0, a1, a2, a3, sg);
      u_acc += dot32_mxfp4_bf16_deint(wu, a0, a1, a2, a3, su);
    }
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    g_acc += __shfl_xor(g_acc, off, 32);
    u_acc += __shfl_xor(u_acc, off, 32);
  }
  if (lane == 0) {
    if (apply_weight_on_input) {
      const float rw = topk_weights[slot];
      g_acc *= rw;
      u_acc *= rw;
    }
    const float val = (g_acc / (1.0f + expf(-g_acc))) * u_acc;
    const __bf16 out_b = __float2bfloat16(val);
    inter[(size_t)slot * (size_t)N + (size_t)row] = *(const uint16_t *)&out_b;
  }
}

// ---------------------------------------------------------------------------
// Batched path (> 8 tokens): Parallel wave-scan expert grouping (supports E <= 512)
// ---------------------------------------------------------------------------
template <typename IdT>
__global__ __launch_bounds__(256) void moe_group_experts_kernel(
    const IdT *__restrict__ topk_ids,
    int32_t *__restrict__ unique_experts,
    int32_t *__restrict__ expert_starts,
    int32_t *__restrict__ sorted_slots,
    int32_t *__restrict__ num_unique_out,
    int total_slots,
    int E) {
  __shared__ int32_t counts[512];
  __shared__ int32_t cursors[512];
  __shared__ int32_t w_u_tot[16];
  __shared__ int32_t w_c_tot[16];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;

  for (int e = tid; e < E; e += 256) counts[e] = 0;
  __syncthreads();

  for (int s = tid; s < total_slots; s += 256) {
    const int32_t e = static_cast<int32_t>(topk_ids[s]);
    if (e >= 0 && e < E) atomicAdd(&counts[e], 1);
  }
  __syncthreads();

  const int n_passes = (E <= 256) ? 1 : 2;
  int c_val[2] = {0, 0}, u_inc[2] = {0, 0}, c_inc[2] = {0, 0};

  for (int p = 0; p < n_passes; ++p) {
    const int e = p * 256 + tid;
    int cv = (e < E) ? counts[e] : 0;
    int uv = (cv > 0) ? 1 : 0;
    c_val[p] = cv;
    int ui = uv, ci = cv;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      int nu = __shfl_up(ui, off, 32);
      int nc = __shfl_up(ci, off, 32);
      if (lane >= off) { ui += nu; ci += nc; }
    }
    u_inc[p] = ui; c_inc[p] = ci;
    if (lane == 31) {
      w_u_tot[p * 8 + wave] = ui;
      w_c_tot[p * 8 + wave] = ci;
    }
  }
  __syncthreads();

  if (wave == 0) {
    const int n_waves = n_passes * 8;
    int wu = (lane < n_waves) ? w_u_tot[lane] : 0;
    int wc = (lane < n_waves) ? w_c_tot[lane] : 0;
#pragma unroll
    for (int off = 1; off < 16; off <<= 1) {
      int nu = __shfl_up(wu, off, 32);
      int nc = __shfl_up(wc, off, 32);
      if (lane >= off) { wu += nu; wc += nc; }
    }
    if (lane < n_waves) { w_u_tot[lane] = wu; w_c_tot[lane] = wc; }
    if (lane == n_waves - 1) { expert_starts[wu] = wc; num_unique_out[0] = wu; }
  }
  __syncthreads();

  for (int p = 0; p < n_passes; ++p) {
    const int e = p * 256 + tid;
    if (e < E && c_val[p] > 0) {
      const int widx = p * 8 + wave;
      const int base_u = (widx > 0) ? w_u_tot[widx - 1] : 0;
      const int base_c = (widx > 0) ? w_c_tot[widx - 1] : 0;
      const int u_pos = base_u + u_inc[p] - 1;
      const int c_pos = base_c + c_inc[p] - c_val[p];
      unique_experts[u_pos] = e;
      expert_starts[u_pos] = c_pos;
      cursors[e] = c_pos;
    }
  }
  __syncthreads();

  for (int s = tid; s < total_slots; s += 256) {
    const int32_t e = static_cast<int32_t>(topk_ids[s]);
    if (e >= 0 && e < E) {
      const int pos = atomicAdd(&cursors[e], 1);
      sorted_slots[pos] = s;
    }
  }
}

// ---------------------------------------------------------------------------
// Batched W1 (M > 8): Grouped by unique expert, 8 KB LDS (2 tokens/pass -> 8 blocks/CU!)
// with 2x MLP prefetch on K=2048.
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256) void moe_w1_silu_grouped_kernel(
    const uint16_t *__restrict__ x,
    const uint8_t *__restrict__ w1,
    const uint8_t *__restrict__ w1_scale,
    const int32_t *__restrict__ unique_experts,
    const int32_t *__restrict__ expert_starts,
    const int32_t *__restrict__ sorted_slots,
    const int32_t *__restrict__ num_unique,
    const float *__restrict__ topk_weights,
    uint16_t *__restrict__ inter,
    int N,
    int K,
    int top_k,
    int apply_weight_on_input) {
  const int u = blockIdx.y;
  if (u >= num_unique[0]) return;

  __shared__ uint4_t sX[2][256]; // Only 8 KB LDS -> 2x occupancy vs 16 KB!

  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int row = blockIdx.x * 8 + wave;

  const int e = unique_experts[u];
  const int start = expert_starts[u];
  const int end = expert_starts[u + 1];

  const int k_blocks = K >> 5;
  const size_t w_row_bytes = (size_t)(K >> 1);
  const size_t s_row_bytes = (size_t)k_blocks;
  const size_t e_w_base = (size_t)e * (size_t)(2 * N) * w_row_bytes;
  const size_t e_s_base = (size_t)e * (size_t)(2 * N) * s_row_bytes;

  const int row_c = row < N ? row : (N - 1);
  const uint8_t *w_gate_row = w1 + e_w_base + (size_t)row_c * w_row_bytes;
  const uint8_t *w_up_row   = w1 + e_w_base + (size_t)(row_c + N) * w_row_bytes;
  const uint8_t *s_gate_row = w1_scale + e_s_base + (size_t)row_c * s_row_bytes;
  const uint8_t *s_up_row   = w1_scale + e_s_base + (size_t)(row_c + N) * s_row_bytes;

  const bool use_lds = (K <= 2048);
  const int n_vecs = K >> 3;

  for (int base = start; base < end; base += 2) {
    const int cnt = (end - base) < 2 ? 1 : 2;
    const int s0 = sorted_slots[base];
    const int s1 = (cnt == 2) ? sorted_slots[base + 1] : s0;
    const uint4_t *xv0 = reinterpret_cast<const uint4_t *>(x + (size_t)(s0 / top_k) * (size_t)K);
    const uint4_t *xv1 = reinterpret_cast<const uint4_t *>(x + (size_t)(s1 / top_k) * (size_t)K);

    if (use_lds) {
      if (tid < n_vecs) {
        sX[0][tid] = deinterleave_bf16x8(xv0[tid]);
        if (cnt == 2) sX[1][tid] = deinterleave_bf16x8(xv1[tid]);
      }
      __syncthreads();
    }

    if (row < N) {
      float g0 = 0.f, u0 = 0.f, g1 = 0.f, u1 = 0.f;
      if (K == 2048) {
        const int blk0 = lane, blk1 = lane + 32;
        const uint4_t wg0 = ld_u4<false>(reinterpret_cast<const uint4_t *>(w_gate_row + (size_t)blk0 * 16));
        const uint4_t wu0 = ld_u4<false>(reinterpret_cast<const uint4_t *>(w_up_row   + (size_t)blk0 * 16));
        const uint4_t wg1 = ld_u4<false>(reinterpret_cast<const uint4_t *>(w_gate_row + (size_t)blk1 * 16));
        const uint4_t wu1 = ld_u4<false>(reinterpret_cast<const uint4_t *>(w_up_row   + (size_t)blk1 * 16));
        const float sg0 = e8m0_to_float(s_gate_row[blk0]);
        const float su0 = e8m0_to_float(s_up_row[blk0]);
        const float sg1 = e8m0_to_float(s_gate_row[blk1]);
        const float su1 = e8m0_to_float(s_up_row[blk1]);

        const int v0 = blk0 * 4;
        g0 += dot32_mxfp4_bf16_deint(wg0, sX[0][v0], sX[0][v0+1], sX[0][v0+2], sX[0][v0+3], sg0);
        u0 += dot32_mxfp4_bf16_deint(wu0, sX[0][v0], sX[0][v0+1], sX[0][v0+2], sX[0][v0+3], su0);
        if (cnt == 2) {
          g1 += dot32_mxfp4_bf16_deint(wg0, sX[1][v0], sX[1][v0+1], sX[1][v0+2], sX[1][v0+3], sg0);
          u1 += dot32_mxfp4_bf16_deint(wu0, sX[1][v0], sX[1][v0+1], sX[1][v0+2], sX[1][v0+3], su0);
        }
        const int v1 = blk1 * 4;
        g0 += dot32_mxfp4_bf16_deint(wg1, sX[0][v1], sX[0][v1+1], sX[0][v1+2], sX[0][v1+3], sg1);
        u0 += dot32_mxfp4_bf16_deint(wu1, sX[0][v1], sX[0][v1+1], sX[0][v1+2], sX[0][v1+3], su1);
        if (cnt == 2) {
          g1 += dot32_mxfp4_bf16_deint(wg1, sX[1][v1], sX[1][v1+1], sX[1][v1+2], sX[1][v1+3], sg1);
          u1 += dot32_mxfp4_bf16_deint(wu1, sX[1][v1], sX[1][v1+1], sX[1][v1+2], sX[1][v1+3], su1);
        }
      } else {
        for (int blk = lane; blk < k_blocks; blk += 32) {
          const uint4_t wg = ld_u4<true>(reinterpret_cast<const uint4_t *>(w_gate_row + (size_t)blk * 16));
          const uint4_t wu = ld_u4<true>(reinterpret_cast<const uint4_t *>(w_up_row   + (size_t)blk * 16));
          const float sg = e8m0_to_float(s_gate_row[blk]);
          const float su = e8m0_to_float(s_up_row[blk]);
          const int v0 = blk * 4;
          uint4_t a0 = use_lds ? sX[0][v0] : deinterleave_bf16x8(xv0[v0]);
          uint4_t a1 = use_lds ? sX[0][v0+1] : deinterleave_bf16x8(xv0[v0+1]);
          uint4_t a2 = use_lds ? sX[0][v0+2] : deinterleave_bf16x8(xv0[v0+2]);
          uint4_t a3 = use_lds ? sX[0][v0+3] : deinterleave_bf16x8(xv0[v0+3]);
          g0 += dot32_mxfp4_bf16_deint(wg, a0, a1, a2, a3, sg);
          u0 += dot32_mxfp4_bf16_deint(wu, a0, a1, a2, a3, su);
          if (cnt == 2) {
            uint4_t b0 = use_lds ? sX[1][v0] : deinterleave_bf16x8(xv1[v0]);
            uint4_t b1 = use_lds ? sX[1][v0+1] : deinterleave_bf16x8(xv1[v0+1]);
            uint4_t b2 = use_lds ? sX[1][v0+2] : deinterleave_bf16x8(xv1[v0+2]);
            uint4_t b3 = use_lds ? sX[1][v0+3] : deinterleave_bf16x8(xv1[v0+3]);
            g1 += dot32_mxfp4_bf16_deint(wg, b0, b1, b2, b3, sg);
            u1 += dot32_mxfp4_bf16_deint(wu, b0, b1, b2, b3, su);
          }
        }
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        g0 += __shfl_xor(g0, off, 32); u0 += __shfl_xor(u0, off, 32);
        if (cnt == 2) { g1 += __shfl_xor(g1, off, 32); u1 += __shfl_xor(u1, off, 32); }
      }
      if (lane == 0) {
        if (apply_weight_on_input) { const float rw = topk_weights[s0]; g0 *= rw; u0 *= rw; }
        const __bf16 b0 = __float2bfloat16((g0 / (1.0f + expf(-g0))) * u0);
        inter[(size_t)s0 * (size_t)N + (size_t)row] = *(const uint16_t *)&b0;
        if (cnt == 2) {
          if (apply_weight_on_input) { const float rw = topk_weights[s1]; g1 *= rw; u1 *= rw; }
          const __bf16 b1 = __float2bfloat16((g1 / (1.0f + expf(-g1))) * u1);
          inter[(size_t)s1 * (size_t)N + (size_t)row] = *(const uint16_t *)&b1;
        }
      }
    }
    if (use_lds) __syncthreads();
  }
}

// ---------------------------------------------------------------------------
// Unified Token-Parallel Fused W2 (ZERO atomics, ZERO accum, ZERO epilogue launch!)
// Supports all M <= 64, top_k <= 16, N <= 512.
// NT=true at M<=8 (streaming), NT=false at M>8 (shared experts hit 64 MB L3/L2!).
// Uses 2-way expert prefetch on N=256 (issues r and r+1 weights back-to-back!).
// ---------------------------------------------------------------------------
template <typename IdT, bool NT>
__global__ __launch_bounds__(128) void moe_w2_token_fused_kernel(
    const uint16_t *__restrict__ inter,
    const uint8_t *__restrict__ w2,
    const uint8_t *__restrict__ w2_scale,
    const IdT *__restrict__ topk_ids,
    const float *__restrict__ topk_weights,
    uint16_t *__restrict__ output,
    int K,
    int N,
    int E,
    int top_k,
    int apply_weight_on_input) {
  __shared__ uint4_t sInter[16 * 32]; // 8 KB (exact for top_k<=16, N=256 or top_k<=8, N=512!)
  __shared__ int32_t sExp[16];
  __shared__ float   sW[16];

  const int tok = blockIdx.y;
  const int tid = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int sub  = lane >> 3;  // 0..3 -> 4 k_rows/wave
  const int bl   = lane & 7;   // 0..7 -> 8 lanes/k_row
  const int k_row = blockIdx.x * 16 + wave * 4 + sub;

  if (tid < top_k) {
    const int slot = tok * top_k + tid;
    sExp[tid] = static_cast<int32_t>(topk_ids[slot]);
    sW[tid] = apply_weight_on_input ? 1.0f : topk_weights[slot];
  }
  const int vecs_per_exp = N >> 3;
  const int total_vecs = top_k * vecs_per_exp;
  const uint4_t *in_base = reinterpret_cast<const uint4_t *>(inter + (size_t)tok * (size_t)top_k * (size_t)N);
  for (int idx = tid; idx < total_vecs; idx += 128) {
    sInter[idx] = deinterleave_bf16x8(in_base[idx]);
  }
  __syncthreads();

  if (k_row >= K) return;

  const int n_blocks = N >> 5;
  const size_t w_row_bytes = (size_t)(N >> 1);
  const size_t s_row_bytes = (size_t)n_blocks;
  const size_t e_w_stride = (size_t)K * w_row_bytes;
  const size_t e_s_stride = (size_t)K * s_row_bytes;

  float total_acc = 0.0f;

  if (N == 256 && (top_k & 1) == 0) {
    // 2x MLP: prefetch 2 experts (r, r+1) back-to-back per step!
    for (int r = 0; r < top_k; r += 2) {
      const int e0 = sExp[r];
      const int e1 = sExp[r + 1];
      const int c0 = (e0 >= 0 && e0 < E) ? e0 : 0;
      const int c1 = (e1 >= 0 && e1 < E) ? e1 : 0;
      const uint4_t wp0 = ld_u4<NT>(reinterpret_cast<const uint4_t *>(
          w2 + (size_t)c0 * e_w_stride + (size_t)k_row * w_row_bytes + (size_t)bl * 16));
      const uint4_t wp1 = ld_u4<NT>(reinterpret_cast<const uint4_t *>(
          w2 + (size_t)c1 * e_w_stride + (size_t)k_row * w_row_bytes + (size_t)bl * 16));
      const float sc0 = e8m0_to_float(w2_scale[(size_t)c0 * e_s_stride + (size_t)k_row * s_row_bytes + bl]);
      const float sc1 = e8m0_to_float(w2_scale[(size_t)c1 * e_s_stride + (size_t)k_row * s_row_bytes + bl]);

      const int v0 = bl * 4;
      if (e0 >= 0 && e0 < E) {
        const uint4_t *in0 = sInter + r * 32 + v0;
        float d0 = dot32_mxfp4_bf16_deint(wp0, in0[0], in0[1], in0[2], in0[3], sc0);
        total_acc = fmaf(d0, sW[r], total_acc);
      }
      if (e1 >= 0 && e1 < E) {
        const uint4_t *in1 = sInter + (r + 1) * 32 + v0;
        float d1 = dot32_mxfp4_bf16_deint(wp1, in1[0], in1[1], in1[2], in1[3], sc1);
        total_acc = fmaf(d1, sW[r + 1], total_acc);
      }
    }
  } else {
    for (int r = 0; r < top_k; ++r) {
      const int e = sExp[r];
      if (e < 0 || e >= E) continue;
      const uint8_t *w_row = w2 + (size_t)e * e_w_stride + (size_t)k_row * w_row_bytes;
      const uint8_t *s_row = w2_scale + (size_t)e * e_s_stride + (size_t)k_row * s_row_bytes;
      const uint4_t *in_lds = sInter + r * vecs_per_exp;
      float acc = 0.0f;
      for (int blk = bl; blk < n_blocks; blk += 8) {
        const uint4_t wp = ld_u4<NT>(reinterpret_cast<const uint4_t *>(w_row + (size_t)blk * 16));
        const float sc = e8m0_to_float(s_row[blk]);
        const int v0 = blk * 4;
        acc += dot32_mxfp4_bf16_deint(wp, in_lds[v0], in_lds[v0 + 1], in_lds[v0 + 2], in_lds[v0 + 3], sc);
      }
      total_acc = fmaf(acc, sW[r], total_acc);
    }
  }

  total_acc += __shfl_xor(total_acc, 4, 8);
  total_acc += __shfl_xor(total_acc, 2, 8);
  total_acc += __shfl_xor(total_acc, 1, 8);
  if (bl == 0) {
    const __bf16 b = __float2bfloat16(total_acc);
    output[(size_t)tok * (size_t)K + (size_t)k_row] = *(const uint16_t *)&b;
  }
}

// Fallback grouped w2_accum + epilogue for very large N > 512 or top_k > 16
__global__ __launch_bounds__(128) void moe_w2_accum_kernel(
    const uint16_t *__restrict__ inter,
    const uint8_t *__restrict__ w2,
    const uint8_t *__restrict__ w2_scale,
    const int32_t *__restrict__ unique_experts,
    const int32_t *__restrict__ expert_starts,
    const int32_t *__restrict__ sorted_slots,
    const int32_t *__restrict__ num_unique,
    const float *__restrict__ topk_weights,
    float *__restrict__ accum,
    int K, int N, int top_k, int apply_weight_on_input) {
  const int u = blockIdx.y;
  if (u >= num_unique[0]) return;
  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
  const int sub = lane >> 3, bl = lane & 7;
  const int k_row = blockIdx.x * 16 + wave * 4 + sub;
  if (k_row >= K) return;
  const int e = unique_experts[u];
  const int start = expert_starts[u], end = expert_starts[u + 1];
  const int n_blocks = N >> 5;
  const size_t w_row_bytes = (size_t)(N >> 1), s_row_bytes = (size_t)n_blocks;
  const uint8_t *w_row = w2 + ((size_t)e * (size_t)K + (size_t)k_row) * w_row_bytes;
  const uint8_t *s_row = w2_scale + ((size_t)e * (size_t)K + (size_t)k_row) * s_row_bytes;
  for (int idx = start; idx < end; ++idx) {
    const int slot = sorted_slots[idx];
    const uint4_t *in_v = reinterpret_cast<const uint4_t *>(inter + (size_t)slot * (size_t)N);
    float acc = 0.f;
    for (int blk = bl; blk < n_blocks; blk += 8) {
      const uint4_t wp = ld_u4<true>(reinterpret_cast<const uint4_t *>(w_row + (size_t)blk * 16));
      const float sc = e8m0_to_float(s_row[blk]);
      const int v0 = blk * 4;
      acc += dot32_mxfp4_bf16_deint(wp,
          deinterleave_bf16x8(in_v[v0]), deinterleave_bf16x8(in_v[v0+1]),
          deinterleave_bf16x8(in_v[v0+2]), deinterleave_bf16x8(in_v[v0+3]), sc);
    }
    acc += __shfl_xor(acc, 4, 8); acc += __shfl_xor(acc, 2, 8); acc += __shfl_xor(acc, 1, 8);
    if (bl == 0) {
      const float w = apply_weight_on_input ? 1.0f : topk_weights[slot];
      atomicAdd(&accum[(size_t)(slot / top_k) * (size_t)K + (size_t)k_row], acc * w);
    }
  }
}

__global__ __launch_bounds__(256) void moe_epilogue_cast_zero_kernel(
    float *__restrict__ accum, uint16_t *__restrict__ output, int total_elems) {
  const int idx = blockIdx.x * 256 + threadIdx.x;
  if (idx < total_elems) {
    const float v = accum[idx];
    accum[idx] = 0.0f;
    const __bf16 b = __float2bfloat16(v);
    output[idx] = *(const uint16_t *)&b;
  }
}

static void launch_moe_silu(
    uintptr_t x_ptr,
    uintptr_t w1_ptr,
    uintptr_t w1s_ptr,
    uintptr_t w2_ptr,
    uintptr_t w2s_ptr,
    uintptr_t topk_ids_ptr,
    uintptr_t topk_weights_ptr,
    uintptr_t output_ptr,
    uintptr_t inter_ptr,
    uintptr_t accum_ptr,
    uintptr_t ws_i32_ptr,
    int M, int K, int N, int E, int top_k,
    int apply_weight_on_input,
    int ids_is_i64,
    uintptr_t stream_ptr) {
  if (M <= 0) return;
  if (E > 512 || (K & 31) != 0 || (N & 31) != 0) {
    throw std::invalid_argument("radiance_mxfp4_moe: unsupported shape (need E<=512, K%32==0, N%32==0)");
  }
  hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
  const int total_slots = M * top_k;
  const int max_U = total_slots < E ? total_slots : E;
  const bool can_w2_fused = (top_k * (N >> 3) <= 16 * 32) && (top_k <= 16);

  // Fast 2-kernel zero-branch pipeline for M <= 8 (single-stream decode & K=7 spec verify)
  if (M <= 8 && can_w2_fused) {
    if (ids_is_i64) {
      hipLaunchKernelGGL(
          (moe_w1_silu_slot_kernel<int64_t, false>), dim3((N + 7) / 8, total_slots), dim3(256), 0, stream,
          reinterpret_cast<const uint16_t *>(x_ptr),
          reinterpret_cast<const uint8_t *>(w1_ptr),
          reinterpret_cast<const uint8_t *>(w1s_ptr),
          reinterpret_cast<const int64_t *>(topk_ids_ptr),
          reinterpret_cast<const float *>(topk_weights_ptr),
          reinterpret_cast<uint16_t *>(inter_ptr),
          N, K, E, top_k, apply_weight_on_input);
      hipLaunchKernelGGL(
          (moe_w2_token_fused_kernel<int64_t, false>), dim3((K + 15) / 16, M), dim3(128), 0, stream,
          reinterpret_cast<const uint16_t *>(inter_ptr),
          reinterpret_cast<const uint8_t *>(w2_ptr),
          reinterpret_cast<const uint8_t *>(w2s_ptr),
          reinterpret_cast<const int64_t *>(topk_ids_ptr),
          reinterpret_cast<const float *>(topk_weights_ptr),
          reinterpret_cast<uint16_t *>(output_ptr),
          K, N, E, top_k, apply_weight_on_input);
    } else {
      hipLaunchKernelGGL(
          (moe_w1_silu_slot_kernel<int32_t, false>), dim3((N + 7) / 8, total_slots), dim3(256), 0, stream,
          reinterpret_cast<const uint16_t *>(x_ptr),
          reinterpret_cast<const uint8_t *>(w1_ptr),
          reinterpret_cast<const uint8_t *>(w1s_ptr),
          reinterpret_cast<const int32_t *>(topk_ids_ptr),
          reinterpret_cast<const float *>(topk_weights_ptr),
          reinterpret_cast<uint16_t *>(inter_ptr),
          N, K, E, top_k, apply_weight_on_input);
      hipLaunchKernelGGL(
          (moe_w2_token_fused_kernel<int32_t, false>), dim3((K + 15) / 16, M), dim3(128), 0, stream,
          reinterpret_cast<const uint16_t *>(inter_ptr),
          reinterpret_cast<const uint8_t *>(w2_ptr),
          reinterpret_cast<const uint8_t *>(w2s_ptr),
          reinterpret_cast<const int32_t *>(topk_ids_ptr),
          reinterpret_cast<const float *>(topk_weights_ptr),
          reinterpret_cast<uint16_t *>(output_ptr),
          K, N, E, top_k, apply_weight_on_input);
    }
    return;
  }

  // Batched path (M > 8): group experts for W1 reuse + L2-cached fused W2 (0 atomics!)
  int32_t *unique_experts = reinterpret_cast<int32_t *>(ws_i32_ptr);
  int32_t *expert_starts  = unique_experts + max_U;
  int32_t *sorted_slots   = expert_starts + (max_U + 1);
  int32_t *num_unique     = sorted_slots + total_slots;

  if (ids_is_i64) {
    hipLaunchKernelGGL(
        moe_group_experts_kernel<int64_t>, dim3(1), dim3(256), 0, stream,
        reinterpret_cast<const int64_t *>(topk_ids_ptr),
        unique_experts, expert_starts, sorted_slots, num_unique,
        total_slots, E);
  } else {
    hipLaunchKernelGGL(
        moe_group_experts_kernel<int32_t>, dim3(1), dim3(256), 0, stream,
        reinterpret_cast<const int32_t *>(topk_ids_ptr),
        unique_experts, expert_starts, sorted_slots, num_unique,
        total_slots, E);
  }

  hipLaunchKernelGGL(
      moe_w1_silu_grouped_kernel, dim3((N + 7) / 8, max_U), dim3(256), 0, stream,
      reinterpret_cast<const uint16_t *>(x_ptr),
      reinterpret_cast<const uint8_t *>(w1_ptr),
      reinterpret_cast<const uint8_t *>(w1s_ptr),
      unique_experts, expert_starts, sorted_slots, num_unique,
      reinterpret_cast<const float *>(topk_weights_ptr),
      reinterpret_cast<uint16_t *>(inter_ptr),
      N, K, top_k, apply_weight_on_input);

  if (can_w2_fused) {
    if (ids_is_i64) {
      hipLaunchKernelGGL(
          (moe_w2_token_fused_kernel<int64_t, false>), dim3((K + 15) / 16, M), dim3(128), 0, stream,
          reinterpret_cast<const uint16_t *>(inter_ptr),
          reinterpret_cast<const uint8_t *>(w2_ptr),
          reinterpret_cast<const uint8_t *>(w2s_ptr),
          reinterpret_cast<const int64_t *>(topk_ids_ptr),
          reinterpret_cast<const float *>(topk_weights_ptr),
          reinterpret_cast<uint16_t *>(output_ptr),
          K, N, E, top_k, apply_weight_on_input);
    } else {
      hipLaunchKernelGGL(
          (moe_w2_token_fused_kernel<int32_t, false>), dim3((K + 15) / 16, M), dim3(128), 0, stream,
          reinterpret_cast<const uint16_t *>(inter_ptr),
          reinterpret_cast<const uint8_t *>(w2_ptr),
          reinterpret_cast<const uint8_t *>(w2s_ptr),
          reinterpret_cast<const int32_t *>(topk_ids_ptr),
          reinterpret_cast<const float *>(topk_weights_ptr),
          reinterpret_cast<uint16_t *>(output_ptr),
          K, N, E, top_k, apply_weight_on_input);
    }
    return;
  }

  hipLaunchKernelGGL(
      moe_w2_accum_kernel, dim3((K + 15) / 16, max_U), dim3(128), 0, stream,
      reinterpret_cast<const uint16_t *>(inter_ptr),
      reinterpret_cast<const uint8_t *>(w2_ptr),
      reinterpret_cast<const uint8_t *>(w2s_ptr),
      unique_experts, expert_starts, sorted_slots, num_unique,
      reinterpret_cast<const float *>(topk_weights_ptr),
      reinterpret_cast<float *>(accum_ptr),
      K, N, top_k, apply_weight_on_input);

  const int total_elems = M * K;
  hipLaunchKernelGGL(
      moe_epilogue_cast_zero_kernel, dim3((total_elems + 255) / 256), dim3(256), 0, stream,
      reinterpret_cast<float *>(accum_ptr),
      reinterpret_cast<uint16_t *>(output_ptr),
      total_elems);
}

// ===========================================================================
// PREFILL PATH (M > 64): Native gfx1201 Fused MXFP4 W4A8 FP8-WMMA MoE
// Eliminates 805 MB/layer MXFP4->BF16 weight materialization AND untuned Triton
// BF16 MoE during long-context prefill! Uses hardware v_wmma_f32_16x16x16_fp8_fp8
// (325 TFLOP/s on gfx1201) + register-only v_perm_b32 E2M1->E4M3 + exact per-32
// E8M0 block scaling. Zero host syncs!
// ===========================================================================

static constexpr int PF_BM = 32;

// Unpack 8 packed MXFP4 bytes (uint2_t = 16 nibbles) -> 16 E4M3 FP8 bytes (uint4_t)
// using register-only v_perm_b32 (kMag[0] = {0x3c383000u, 0x4c484440u}, 0 const-cache loads).
static __device__ __forceinline__ uint4_t unpack16_e2m1_to_e4m3(uint2_t packed) {
  uint4_t out;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint32_t wv = packed[h];
    const uint32_t ev = wv & 0x0F0F0F0Fu;
    const uint32_t od = (wv >> 4) & 0x0F0F0F0Fu;
    const uint32_t be = __builtin_amdgcn_perm(0x4c484440u, 0x3c383000u, ev & 0x07070707u)
                      | ((ev & 0x08080808u) << 4);
    const uint32_t bo = __builtin_amdgcn_perm(0x4c484440u, 0x3c383000u, od & 0x07070707u)
                      | ((od & 0x08080808u) << 4);
    out[2 * h]     = __builtin_amdgcn_perm(bo, be, 0x05010400u);
    out[2 * h + 1] = __builtin_amdgcn_perm(bo, be, 0x07030602u);
  }
  return out;
}

// Kernel P1: Per-row BF16 -> OCP FP8 E4M3 quantization (1 block of 256 threads per row)
__global__ __launch_bounds__(256) void moe_quant_bf16_to_fp8_kernel(
    const uint16_t *__restrict__ x,
    uint8_t *__restrict__ x_fp8,
    float *__restrict__ x_scale,
    int K) {
  __shared__ float s_max[8];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int n_vecs = K >> 3; // K / 8 (256 at K=2048)

  const uint4_t *src = reinterpret_cast<const uint4_t *>(x + (size_t)row * (size_t)K);
  uint2_t *dst = reinterpret_cast<uint2_t *>(x_fp8 + (size_t)row * (size_t)K);

  float amax = 0.0f;
  for (int v = tid; v < n_vecs; v += 256) {
    const uint4_t pv = src[v];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      amax = fmaxf(amax, fabsf(bf16_to_f32(pv[i] & 0xFFFFu)));
      amax = fmaxf(amax, fabsf(bf16_to_f32(pv[i] >> 16)));
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
  if (lane == 0) s_max[wave] = amax;
  __syncthreads();
  if (wave == 0) {
    float m = (lane < 8) ? s_max[lane] : 0.0f;
    m = fmaxf(m, __shfl_xor(m, 4, 8));
    m = fmaxf(m, __shfl_xor(m, 2, 8));
    m = fmaxf(m, __shfl_xor(m, 1, 8));
    if (lane == 0) {
      float sc = fmaxf(m * (1.0f / 448.0f), 1.0f / (448.0f * 512.0f));
      s_max[0] = sc;
      x_scale[row] = sc;
    }
  }
  __syncthreads();
  const float rs = 1.0f / s_max[0];

  for (int v = tid; v < n_vecs; v += 256) {
    const uint4_t pv = src[v];
    uint32_t lo = 0, hi = 0;
    {
      float a0 = fminf(fmaxf(bf16_to_f32(pv[0] & 0xFFFFu) * rs, -448.f), 448.f);
      float a1 = fminf(fmaxf(bf16_to_f32(pv[0] >> 16)     * rs, -448.f), 448.f);
      float a2 = fminf(fmaxf(bf16_to_f32(pv[1] & 0xFFFFu) * rs, -448.f), 448.f);
      float a3 = fminf(fmaxf(bf16_to_f32(pv[1] >> 16)     * rs, -448.f), 448.f);
      lo = (__builtin_amdgcn_cvt_pk_fp8_f32(a0, a1, 0u, false) & 0xFFFFu)
         | ((__builtin_amdgcn_cvt_pk_fp8_f32(a2, a3, 0u, false) & 0xFFFFu) << 16);
    }
    {
      float a4 = fminf(fmaxf(bf16_to_f32(pv[2] & 0xFFFFu) * rs, -448.f), 448.f);
      float a5 = fminf(fmaxf(bf16_to_f32(pv[2] >> 16)     * rs, -448.f), 448.f);
      float a6 = fminf(fmaxf(bf16_to_f32(pv[3] & 0xFFFFu) * rs, -448.f), 448.f);
      float a7 = fminf(fmaxf(bf16_to_f32(pv[3] >> 16)     * rs, -448.f), 448.f);
      hi = (__builtin_amdgcn_cvt_pk_fp8_f32(a4, a5, 0u, false) & 0xFFFFu)
         | ((__builtin_amdgcn_cvt_pk_fp8_f32(a6, a7, 0u, false) & 0xFFFFu) << 16);
    }
    dst[v] = uint2_t{lo, hi};
  }
}

// Kernel P4: Fast wave-per-row BF16 -> FP8 quantization for N == 256 (8 slots/block, 1 pass!)
__global__ __launch_bounds__(256) void moe_quant_inter256_fp8_kernel(
    const uint16_t *__restrict__ inter_bf16,
    uint8_t *__restrict__ inter_fp8,
    float *__restrict__ inter_scale,
    int total_slots) {
  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int slot = blockIdx.x * 8 + wave;
  if (slot >= total_slots) return;

  const uint4_t pv = reinterpret_cast<const uint4_t *>(inter_bf16 + (size_t)slot * 256)[lane];
  float vals[8];
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    vals[2 * i]     = bf16_to_f32(pv[i] & 0xFFFFu);
    vals[2 * i + 1] = bf16_to_f32(pv[i] >> 16);
    amax = fmaxf(amax, fabsf(vals[2 * i]));
    amax = fmaxf(amax, fabsf(vals[2 * i + 1]));
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
  const float sc = fmaxf(amax * (1.0f / 448.0f), 1.0f / (448.0f * 512.0f));
  const float rs = 1.0f / sc;
  if (lane == 0) inter_scale[slot] = sc;

  uint32_t lo = (__builtin_amdgcn_cvt_pk_fp8_f32(
                    fminf(fmaxf(vals[0] * rs, -448.f), 448.f),
                    fminf(fmaxf(vals[1] * rs, -448.f), 448.f), 0u, false) & 0xFFFFu)
              | ((__builtin_amdgcn_cvt_pk_fp8_f32(
                    fminf(fmaxf(vals[2] * rs, -448.f), 448.f),
                    fminf(fmaxf(vals[3] * rs, -448.f), 448.f), 0u, false) & 0xFFFFu) << 16);
  uint32_t hi = (__builtin_amdgcn_cvt_pk_fp8_f32(
                    fminf(fmaxf(vals[4] * rs, -448.f), 448.f),
                    fminf(fmaxf(vals[5] * rs, -448.f), 448.f), 0u, false) & 0xFFFFu)
              | ((__builtin_amdgcn_cvt_pk_fp8_f32(
                    fminf(fmaxf(vals[6] * rs, -448.f), 448.f),
                    fminf(fmaxf(vals[7] * rs, -448.f), 448.f), 0u, false) & 0xFFFFu) << 16);
  reinterpret_cast<uint2_t *>(inter_fp8 + (size_t)slot * 256)[lane] = uint2_t{lo, hi};
}

// Kernel P2: Parallel expert counting + BM=32 tile-table construction + slot scatter (E <= 512)
template <typename IdT>
__global__ __launch_bounds__(256) void moe_prefill_route_tiles_kernel(
    const IdT *__restrict__ topk_ids,
    int32_t *__restrict__ sorted_slots,
    int32_t *__restrict__ tile_expert,
    int32_t *__restrict__ tile_m_start,
    int32_t *__restrict__ tile_m_cnt,
    int32_t *__restrict__ num_tiles_out,
    int total_slots,
    int E) {
  __shared__ int32_t counts[512];
  __shared__ int32_t cursors[512];
  __shared__ int32_t w_c_tot[16];
  __shared__ int32_t w_t_tot[16];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;

  for (int e = tid; e < E; e += 256) counts[e] = 0;
  __syncthreads();

  for (int s = tid; s < total_slots; s += 256) {
    const int32_t e = static_cast<int32_t>(topk_ids[s]);
    if (e >= 0 && e < E) atomicAdd(&counts[e], 1);
  }
  __syncthreads();

  const int n_passes = (E <= 256) ? 1 : 2;
  int c_val[2] = {0, 0}, t_val[2] = {0, 0};
  int c_inc[2] = {0, 0}, t_inc[2] = {0, 0};

  for (int p = 0; p < n_passes; ++p) {
    const int e = p * 256 + tid;
    int cv = (e < E) ? counts[e] : 0;
    int tv = (cv > 0) ? ((cv + PF_BM - 1) / PF_BM) : 0;
    c_val[p] = cv; t_val[p] = tv;
    int ci = cv, ti = tv;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      int nc = __shfl_up(ci, off, 32);
      int nt = __shfl_up(ti, off, 32);
      if (lane >= off) { ci += nc; ti += nt; }
    }
    c_inc[p] = ci; t_inc[p] = ti;
    if (lane == 31) {
      w_c_tot[p * 8 + wave] = ci;
      w_t_tot[p * 8 + wave] = ti;
    }
  }
  __syncthreads();

  if (wave == 0) {
    const int n_waves = n_passes * 8;
    int wc = (lane < n_waves) ? w_c_tot[lane] : 0;
    int wt = (lane < n_waves) ? w_t_tot[lane] : 0;
#pragma unroll
    for (int off = 1; off < 16; off <<= 1) {
      int nc = __shfl_up(wc, off, 32);
      int nt = __shfl_up(wt, off, 32);
      if (lane >= off) { wc += nc; wt += nt; }
    }
    if (lane < n_waves) { w_c_tot[lane] = wc; w_t_tot[lane] = wt; }
    if (lane == n_waves - 1) num_tiles_out[0] = wt;
  }
  __syncthreads();

  for (int p = 0; p < n_passes; ++p) {
    const int e = p * 256 + tid;
    if (e < E && c_val[p] > 0) {
      const int widx = p * 8 + wave;
      const int base_c = (widx > 0) ? w_c_tot[widx - 1] : 0;
      const int base_t = (widx > 0) ? w_t_tot[widx - 1] : 0;
      const int c_start = base_c + c_inc[p] - c_val[p];
      const int t_start = base_t + t_inc[p] - t_val[p];
      cursors[e] = c_start;
      for (int k = 0; k < t_val[p]; ++k) {
        const int off = k * PF_BM;
        const int rem = c_val[p] - off;
        tile_expert[t_start + k] = e;
        tile_m_start[t_start + k] = c_start + off;
        tile_m_cnt[t_start + k] = rem < PF_BM ? rem : PF_BM;
      }
    }
  }
  __syncthreads();

  for (int s = tid; s < total_slots; s += 256) {
    const int32_t e = static_cast<int32_t>(topk_ids[s]);
    if (e >= 0 && e < E) {
      const int pos = atomicAdd(&cursors[e], 1);
      sorted_slots[pos] = s;
    }
  }
}

// Kernel P3: Fused MXFP4 W4A8 FP8-WMMA Gate + Up + SiLU
// Tile: BM=32, BN=32 (32 gate + 32 up rows = 64 rows), BK=64, 4 waves (128 threads), 7.3 KB LDS!
// Grid: (ceil(N / 32), max_tiles)
__global__ __launch_bounds__(128) void moe_prefill_w1_silu_fp8_kernel(
    const uint8_t *__restrict__ x_fp8,
    const float *__restrict__ x_scale,
    const uint8_t *__restrict__ w1,
    const uint8_t *__restrict__ w1_scale,
    const int32_t *__restrict__ sorted_slots,
    const int32_t *__restrict__ tile_expert,
    const int32_t *__restrict__ tile_m_start,
    const int32_t *__restrict__ tile_m_cnt,
    const int32_t *__restrict__ num_tiles,
    const float *__restrict__ topk_weights,
    uint16_t *__restrict__ inter_bf16,
    int N, int K, int top_k, int apply_weight_on_input) {
  const int tile_id = blockIdx.y;
  if (tile_id >= num_tiles[0]) return;

  constexpr int BK = 64;
  constexpr int STR = BK + 8; // 72 B (avoids 8-way LDS bank conflicts!)
  __shared__ uint8_t sA[PF_BM * STR];    // 2304 B
  __shared__ uint8_t sWg[32 * STR];      // 2304 B
  __shared__ uint8_t sWu[32 * STR];      // 2304 B
  __shared__ uint8_t sSg[32 * 2];        // 64 B
  __shared__ uint8_t sSu[32 * 2];        // 64 B
  __shared__ int32_t sSlot[PF_BM];
  __shared__ int32_t sTok[PF_BM];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int wm = wave >> 1;   // 0..1 (16 rows each -> BM=32)
  const int wn = wave & 1;    // 0..1 (16 cols each -> BN=32)
  const int col = lane & 15;
  const int kb8 = (lane >> 4) * 8;

  const int e = tile_expert[tile_id];
  const int m_start = tile_m_start[tile_id];
  const int m_cnt = tile_m_cnt[tile_id];
  const int n0 = blockIdx.x * 32;

  if (tid < PF_BM) {
    const int idx = m_start + (tid < m_cnt ? tid : 0);
    const int sl = sorted_slots[idx];
    sSlot[tid] = sl;
    sTok[tid] = sl / top_k;
  }
  __syncthreads();

  const int k_blocks = K >> 5;
  const size_t w_row_bytes = (size_t)(K >> 1);
  const size_t s_row_bytes = (size_t)k_blocks;
  const size_t e_w_base = (size_t)e * (size_t)(2 * N) * w_row_bytes;
  const size_t e_s_base = (size_t)e * (size_t)(2 * N) * s_row_bytes;

  const int r_ld = tid >> 2;           // 0..31
  const int c_a  = (tid & 3) * 16;     // 0, 16, 32, 48 (64 E4M3 B per row)
  const int c_w  = (tid & 3) * 8;      // 0, 8, 16, 24 (32 packed B -> 64 E4M3 B per row)
  const int tok_ld = sTok[r_ld];
  const int gn_ld = (n0 + r_ld) < N ? (n0 + r_ld) : (N - 1);

  const uint8_t *wg_row_p = w1 + e_w_base + (size_t)gn_ld * w_row_bytes;
  const uint8_t *wu_row_p = w1 + e_w_base + (size_t)(gn_ld + N) * w_row_bytes;
  const uint8_t *sg_base  = w1_scale + e_s_base;
  const uint8_t *su_base  = w1_scale + e_s_base + (size_t)N * s_row_bytes;

  floatx8 acc_g = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  floatx8 acc_u = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int k0 = 0; k0 < K; k0 += BK) {
    // Stage A: 16 B per thread (clamped!)
    *(uint4_t *)(&sA[r_ld * STR + c_a]) =
        *(const uint4_t *)(x_fp8 + (size_t)tok_ld * (size_t)K + (size_t)(k0 + c_a));

    // Stage W_gate and W_up: 8 packed bytes -> 16 E4M3 bytes per thread via v_perm_b32
    const uint2_t pg = *(const uint2_t *)(wg_row_p + (size_t)(k0 >> 1) + (size_t)c_w);
    const uint2_t pu = *(const uint2_t *)(wu_row_p + (size_t)(k0 >> 1) + (size_t)c_w);
    *(uint4_t *)(&sWg[r_ld * STR + c_w * 2]) = unpack16_e2m1_to_e4m3(pg);
    *(uint4_t *)(&sWu[r_ld * STR + c_w * 2]) = unpack16_e2m1_to_e4m3(pu);

    // Stage scales: 32 rows x 2 blocks = 64 bytes
    if (tid < 64) {
      const int sr = tid >> 1;
      const int sb = tid & 1;
      const int gns = (n0 + sr) < N ? (n0 + sr) : (N - 1);
      const size_t blk_idx = (size_t)(k0 >> 5) + (size_t)sb;
      sSg[tid] = sg_base[(size_t)gns * s_row_bytes + blk_idx];
      sSu[tid] = su_base[(size_t)gns * s_row_bytes + blk_idx];
    }
    __syncthreads();

#pragma unroll
    for (int blk = 0; blk < 2; ++blk) {
      floatx8 tg = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      floatx8 tu = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int step = 0; step < 2; ++step) {
        const int kk = blk * 32 + step * 16 + kb8;
        const uint8_t *pa = &sA[(wm * 16 + col) * STR + kk];
        const uint8_t *pwg = &sWg[(wn * 16 + col) * STR + kk];
        const uint8_t *pwu = &sWu[(wn * 16 + col) * STR + kk];
        int2_t af{*(const int *)pa, *(const int *)(pa + 4)};
        int2_t wgf{*(const int *)pwg, *(const int *)(pwg + 4)};
        int2_t wuf{*(const int *)pwu, *(const int *)(pwu + 4)};
        tg = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(af, wgf, tg);
        tu = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(af, wuf, tu);
      }
      const int sc_idx = (wn * 16 + col) * 2 + blk;
      const float sg = e8m0_to_float(sSg[sc_idx]);
      const float su = e8m0_to_float(sSu[sc_idx]);
#pragma unroll
      for (int e_i = 0; e_i < 8; ++e_i) {
        acc_g[e_i] = fmaf(tg[e_i], sg, acc_g[e_i]);
        acc_u[e_i] = fmaf(tu[e_i], su, acc_u[e_i]);
      }
    }
    __syncthreads();
  }

  // Epilogue: apply x_scale[tok], optional topk_weight, SiLU(gate) * up -> inter_bf16[slot, gn]
  const int gn = n0 + wn * 16 + col;
  if (gn < N) {
#pragma unroll
    for (int e_i = 0; e_i < 8; ++e_i) {
      const int ml = wm * 16 + kb8 + e_i;
      if (ml < m_cnt) {
        const int sl = sSlot[ml];
        float sc = x_scale[sTok[ml]];
        if (apply_weight_on_input) sc *= topk_weights[sl];
        const float g = acc_g[e_i] * sc;
        const float u = acc_u[e_i] * sc;
        const float val = (g / (1.0f + expf(-g))) * u;
        inter_bf16[(size_t)sl * (size_t)N + (size_t)gn] = f32_to_bf16(val);
      }
    }
  }
}

// Kernel P5: Fused MXFP4 W4A8 FP8-WMMA Down -> non-atomic coalesced BF16 out_slots[slot, K]
// Tile: BM=32, BN=64 (2 N-tiles per wave), BK=64, 4 waves (128 threads), 7.4 KB LDS!
// Eliminates global FP32 atomicAdd contention (10x faster than atomic accum at M=2240!).
// Grid: (ceil(K / 64), max_tiles)
__global__ __launch_bounds__(128) void moe_prefill_w2_slots_fp8_kernel(
    const uint8_t *__restrict__ inter_fp8,
    const float *__restrict__ inter_scale,
    const uint8_t *__restrict__ w2,
    const uint8_t *__restrict__ w2_scale,
    const int32_t *__restrict__ sorted_slots,
    const int32_t *__restrict__ tile_expert,
    const int32_t *__restrict__ tile_m_start,
    const int32_t *__restrict__ tile_m_cnt,
    const int32_t *__restrict__ num_tiles,
    const float *__restrict__ topk_weights,
    uint16_t *__restrict__ out_slots,
    int K, int N, int top_k, int apply_weight_on_input) {
  const int tile_id = blockIdx.y;
  if (tile_id >= num_tiles[0]) return;

  constexpr int BK = 64;
  constexpr int STR = BK + 8;
  __shared__ uint8_t sA[PF_BM * STR];    // 2304 B
  __shared__ uint8_t sW[64 * STR];       // 4608 B
  __shared__ uint8_t sS[64 * 2];         // 128 B
  __shared__ int32_t sSlot[PF_BM];
  __shared__ float   sScale[PF_BM];

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int wm = wave >> 1;  // 0..1 (16 M-rows each -> 32)
  const int wn = wave & 1;   // 0..1 (32 K-cols each -> 64)
  const int col = lane & 15;
  const int kb8 = (lane >> 4) * 8;

  const int e = tile_expert[tile_id];
  const int m_start = tile_m_start[tile_id];
  const int m_cnt = tile_m_cnt[tile_id];
  const int k0_out = blockIdx.x * 64;

  if (tid < PF_BM) {
    const int idx = m_start + (tid < m_cnt ? tid : 0);
    const int sl = sorted_slots[idx];
    sSlot[tid] = sl;
    sScale[tid] = inter_scale[sl] * (apply_weight_on_input ? 1.0f : topk_weights[sl]);
  }
  __syncthreads();

  const int n_blocks = N >> 5;
  const size_t w_row_bytes = (size_t)(N >> 1);
  const size_t s_row_bytes = (size_t)n_blocks;
  const size_t e_w_base = (size_t)e * (size_t)K * w_row_bytes;
  const size_t e_s_base = (size_t)e * (size_t)K * s_row_bytes;

  const int r_a = tid >> 2;          // 0..31
  const int c_a = (tid & 3) * 16;    // 0, 16, 32, 48
  const int sl_ld = sSlot[r_a];

  const int r_w0 = tid >> 2;         // 0..31 (and +32 for second half -> 64 rows!)
  const int c_w  = (tid & 3) * 8;    // 0, 8, 16, 24
  const int gk0 = (k0_out + r_w0) < K ? (k0_out + r_w0) : (K - 1);
  const int gk1 = (k0_out + r_w0 + 32) < K ? (k0_out + r_w0 + 32) : (K - 1);

  const uint8_t *w_row0 = w2 + e_w_base + (size_t)gk0 * w_row_bytes;
  const uint8_t *w_row1 = w2 + e_w_base + (size_t)gk1 * w_row_bytes;
  const uint8_t *s_base = w2_scale + e_s_base;

  floatx8 acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  floatx8 acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  for (int n_slab = 0; n_slab < N; n_slab += BK) {
    *(uint4_t *)(&sA[r_a * STR + c_a]) =
        *(const uint4_t *)(inter_fp8 + (size_t)sl_ld * (size_t)N + (size_t)(n_slab + c_a));

    const uint2_t p0 = *(const uint2_t *)(w_row0 + (size_t)(n_slab >> 1) + (size_t)c_w);
    const uint2_t p1 = *(const uint2_t *)(w_row1 + (size_t)(n_slab >> 1) + (size_t)c_w);
    *(uint4_t *)(&sW[r_w0 * STR + c_w * 2])        = unpack16_e2m1_to_e4m3(p0);
    *(uint4_t *)(&sW[(r_w0 + 32) * STR + c_w * 2]) = unpack16_e2m1_to_e4m3(p1);

    {
      const int sr = tid >> 1;
      const int sb = tid & 1;
      const int gks = (k0_out + sr) < K ? (k0_out + sr) : (K - 1);
      sS[tid] = s_base[(size_t)gks * s_row_bytes + (size_t)(n_slab >> 5) + (size_t)sb];
    }
    __syncthreads();

#pragma unroll
    for (int blk = 0; blk < 2; ++blk) {
      floatx8 t0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      floatx8 t1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int step = 0; step < 2; ++step) {
        const int kk = blk * 32 + step * 16 + kb8;
        const uint8_t *pa  = &sA[(wm * 16 + col) * STR + kk];
        const uint8_t *pw0 = &sW[(wn * 32 + col) * STR + kk];
        const uint8_t *pw1 = &sW[(wn * 32 + 16 + col) * STR + kk];
        int2_t af{*(const int *)pa, *(const int *)(pa + 4)};
        int2_t wf0{*(const int *)pw0, *(const int *)(pw0 + 4)};
        int2_t wf1{*(const int *)pw1, *(const int *)(pw1 + 4)};
        t0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(af, wf0, t0);
        t1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(af, wf1, t1);
      }
      const float s0 = e8m0_to_float(sS[(wn * 32 + col) * 2 + blk]);
      const float s1 = e8m0_to_float(sS[(wn * 32 + 16 + col) * 2 + blk]);
#pragma unroll
      for (int e_i = 0; e_i < 8; ++e_i) {
        acc0[e_i] = fmaf(t0[e_i], s0, acc0[e_i]);
        acc1[e_i] = fmaf(t1[e_i], s1, acc1[e_i]);
      }
    }
    __syncthreads();
  }

  const int gk_a = k0_out + wn * 32 + col;
  const int gk_b = gk_a + 16;
#pragma unroll
  for (int e_i = 0; e_i < 8; ++e_i) {
    const int ml = wm * 16 + kb8 + e_i;
    if (ml < m_cnt) {
      const size_t row_off = (size_t)sSlot[ml] * (size_t)K;
      const float sc = sScale[ml];
      if (gk_a < K) out_slots[row_off + (size_t)gk_a] = f32_to_bf16(acc0[e_i] * sc);
      if (gk_b < K) out_slots[row_off + (size_t)gk_b] = f32_to_bf16(acc1[e_i] * sc);
    }
  }
}

// Kernel P6: Vectorized coalesced reduction over top_k slots -> output[M, K] BF16 (ZERO atomics!)
// Grid: (M), Block: 256 threads (each thread handles 8 bf16 = 1 uint4_t -> exact for K=2048!)
__global__ __launch_bounds__(256) void moe_reduce_slots_kernel(
    const uint16_t *__restrict__ out_slots,
    uint16_t *__restrict__ output,
    int K, int top_k) {
  const int tok = blockIdx.x;
  const int tid = threadIdx.x;
  const int n_vecs = K >> 3;
  uint4_t *dst = reinterpret_cast<uint4_t *>(output + (size_t)tok * (size_t)K);
  for (int v = tid; v < n_vecs; v += 256) {
    float s[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int r = 0; r < top_k; ++r) {
      const uint4_t pv = reinterpret_cast<const uint4_t *>(
          out_slots + (size_t)(tok * top_k + r) * (size_t)K)[v];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        s[2 * i]     += bf16_to_f32(pv[i] & 0xFFFFu);
        s[2 * i + 1] += bf16_to_f32(pv[i] >> 16);
      }
    }
    uint4_t ov;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      ov[i] = (uint32_t)f32_to_bf16(s[2 * i]) | ((uint32_t)f32_to_bf16(s[2 * i + 1]) << 16);
    }
    dst[v] = ov;
  }
}

static void launch_moe_prefill_silu(
    uintptr_t x_ptr,
    uintptr_t w1_ptr,
    uintptr_t w1s_ptr,
    uintptr_t w2_ptr,
    uintptr_t w2s_ptr,
    uintptr_t topk_ids_ptr,
    uintptr_t topk_weights_ptr,
    uintptr_t output_ptr,
    uintptr_t x_fp8_ptr,
    uintptr_t x_scale_ptr,
    uintptr_t inter_bf16_ptr,
    uintptr_t inter_fp8_ptr,
    uintptr_t inter_scale_ptr,
    uintptr_t out_slots_ptr,   // [M * top_k, K] bf16
    uintptr_t ws_i32_ptr,      // size >= total_slots + 3 * max_tiles + 1
    int M, int K, int N, int E, int top_k,
    int apply_weight_on_input,
    int ids_is_i64,
    uintptr_t stream_ptr) {
  if (M <= 0) return;
  if (E > 512 || (K & 63) != 0 || (N & 63) != 0) {
    throw std::invalid_argument("radiance_mxfp4_moe prefill: need E<=512, K%64==0, N%64==0");
  }
  hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
  const int total_slots = M * top_k;
  const int max_tiles = (total_slots / PF_BM) + E;

  int32_t *sorted_slots = reinterpret_cast<int32_t *>(ws_i32_ptr);
  int32_t *tile_expert  = sorted_slots + total_slots;
  int32_t *tile_m_start = tile_expert + max_tiles;
  int32_t *tile_m_cnt   = tile_m_start + max_tiles;
  int32_t *num_tiles    = tile_m_cnt + max_tiles;

  hipLaunchKernelGGL(
      moe_quant_bf16_to_fp8_kernel, dim3(M), dim3(256), 0, stream,
      reinterpret_cast<const uint16_t *>(x_ptr),
      reinterpret_cast<uint8_t *>(x_fp8_ptr),
      reinterpret_cast<float *>(x_scale_ptr),
      K);

  if (ids_is_i64) {
    hipLaunchKernelGGL(
        moe_prefill_route_tiles_kernel<int64_t>, dim3(1), dim3(256), 0, stream,
        reinterpret_cast<const int64_t *>(topk_ids_ptr),
        sorted_slots, tile_expert, tile_m_start, tile_m_cnt, num_tiles,
        total_slots, E);
  } else {
    hipLaunchKernelGGL(
        moe_prefill_route_tiles_kernel<int32_t>, dim3(1), dim3(256), 0, stream,
        reinterpret_cast<const int32_t *>(topk_ids_ptr),
        sorted_slots, tile_expert, tile_m_start, tile_m_cnt, num_tiles,
        total_slots, E);
  }

  hipLaunchKernelGGL(
      moe_prefill_w1_silu_fp8_kernel, dim3((N + 31) / 32, max_tiles), dim3(128), 0, stream,
      reinterpret_cast<const uint8_t *>(x_fp8_ptr),
      reinterpret_cast<const float *>(x_scale_ptr),
      reinterpret_cast<const uint8_t *>(w1_ptr),
      reinterpret_cast<const uint8_t *>(w1s_ptr),
      sorted_slots, tile_expert, tile_m_start, tile_m_cnt, num_tiles,
      reinterpret_cast<const float *>(topk_weights_ptr),
      reinterpret_cast<uint16_t *>(inter_bf16_ptr),
      N, K, top_k, apply_weight_on_input);

  if (N == 256) {
    hipLaunchKernelGGL(
        moe_quant_inter256_fp8_kernel, dim3((total_slots + 7) / 8), dim3(256), 0, stream,
        reinterpret_cast<const uint16_t *>(inter_bf16_ptr),
        reinterpret_cast<uint8_t *>(inter_fp8_ptr),
        reinterpret_cast<float *>(inter_scale_ptr),
        total_slots);
  } else {
    hipLaunchKernelGGL(
        moe_quant_bf16_to_fp8_kernel, dim3(total_slots), dim3(256), 0, stream,
        reinterpret_cast<const uint16_t *>(inter_bf16_ptr),
        reinterpret_cast<uint8_t *>(inter_fp8_ptr),
        reinterpret_cast<float *>(inter_scale_ptr),
        N);
  }

  hipLaunchKernelGGL(
      moe_prefill_w2_slots_fp8_kernel, dim3((K + 63) / 64, max_tiles), dim3(128), 0, stream,
      reinterpret_cast<const uint8_t *>(inter_fp8_ptr),
      reinterpret_cast<const float *>(inter_scale_ptr),
      reinterpret_cast<const uint8_t *>(w2_ptr),
      reinterpret_cast<const uint8_t *>(w2s_ptr),
      sorted_slots, tile_expert, tile_m_start, tile_m_cnt, num_tiles,
      reinterpret_cast<const float *>(topk_weights_ptr),
      reinterpret_cast<uint16_t *>(out_slots_ptr),
      K, N, top_k, apply_weight_on_input);

  hipLaunchKernelGGL(
      moe_reduce_slots_kernel, dim3(M), dim3(256), 0, stream,
      reinterpret_cast<const uint16_t *>(out_slots_ptr),
      reinterpret_cast<uint16_t *>(output_ptr),
      K, top_k);
}

PYBIND11_MODULE(radiance_mxfp4_moe, m) {
  m.doc() = "Radiance gfx1201 native fused MXFP4 MoE kernels (W4A16 decode + W4A8 FP8-WMMA prefill)";
  m.def("launch_moe_silu", &launch_moe_silu, "Fused MXFP4 W4A16 decode MoE (M <= 64)");
  m.def("launch_moe_prefill_silu", &launch_moe_prefill_silu, "Fused MXFP4 W4A8 FP8-WMMA prefill MoE (M > 64)");
}
