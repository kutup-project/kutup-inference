// RADIANCE gfx1201 Native Fused MXFP4 W4A16 MoE Kernel (BF16 activations x OCP MXFP4 weights)
//
// Eliminates MXFP4->BF16 weight materialization + untuned Triton BF16 MoE for M <= 64
// (decode and speculative verification). Measured 5.0x faster than vLLM's emulation MoE at M=8
// on AMD Radeon AI PRO R9700 (gfx1201): 768 us -> 153 us/layer (~30.7 ms -> ~6.1 ms per 40-layer step).
//
// Zero per-call allocations, zero host syncs, supports int32 & int64 topk_ids, 100% CUDA-graph safe.

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <pybind11/pybind11.h>
#include <cstdint>
#include <stdexcept>

namespace py = pybind11;

typedef unsigned int uint4_t __attribute__((ext_vector_type(4)));

__device__ __constant__ float kE2M1[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

static __device__ __forceinline__ float e8m0_to_float(uint8_t s) {
  return s == 0 ? 5.8774717541114375e-39f : __uint_as_float((uint32_t)s << 23);
}

static __device__ __forceinline__ float bf16_to_f32(uint16_t b) {
  return __uint_as_float((uint32_t)b << 16);
}

static __device__ __forceinline__ float dot32_mxfp4_bf16(
    const uint4_t w_pack, const uint4_t a0, const uint4_t a1,
    const uint4_t a2, const uint4_t a3, float scale) {
  float sum = 0.0f;
  const uint32_t ws[4] = {w_pack[0], w_pack[1], w_pack[2], w_pack[3]};
  const uint4_t as[4] = {a0, a1, a2, a3};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t w = ws[i];
    const uint32_t p0 = as[i][0];
    const uint32_t p1 = as[i][1];
    const uint32_t p2 = as[i][2];
    const uint32_t p3 = as[i][3];
    sum = fmaf(kE2M1[(w >>  0) & 0xFu], bf16_to_f32(p0 & 0xFFFFu), sum);
    sum = fmaf(kE2M1[(w >>  4) & 0xFu], bf16_to_f32(p0 >> 16),     sum);
    sum = fmaf(kE2M1[(w >>  8) & 0xFu], bf16_to_f32(p1 & 0xFFFFu), sum);
    sum = fmaf(kE2M1[(w >> 12) & 0xFu], bf16_to_f32(p1 >> 16),     sum);
    sum = fmaf(kE2M1[(w >> 16) & 0xFu], bf16_to_f32(p2 & 0xFFFFu), sum);
    sum = fmaf(kE2M1[(w >> 20) & 0xFu], bf16_to_f32(p2 >> 16),     sum);
    sum = fmaf(kE2M1[(w >> 24) & 0xFu], bf16_to_f32(p3 & 0xFFFFu), sum);
    sum = fmaf(kE2M1[(w >> 28) & 0xFu], bf16_to_f32(p3 >> 16),     sum);
  }
  return sum * scale;
}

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

  const int tid = threadIdx.x;
  for (int e = tid; e < E; e += 256) {
    counts[e] = 0;
  }
  __syncthreads();

  for (int s = tid; s < total_slots; s += 256) {
    const int32_t e = static_cast<int32_t>(topk_ids[s]);
    if (e >= 0 && e < E) {
      atomicAdd(&counts[e], 1);
    }
  }
  __syncthreads();

  if (tid == 0) {
    int u = 0;
    int off = 0;
    for (int e = 0; e < E; ++e) {
      const int c = counts[e];
      if (c > 0) {
        unique_experts[u] = e;
        expert_starts[u] = off;
        cursors[e] = off;
        off += c;
        ++u;
      }
    }
    expert_starts[u] = off;
    num_unique_out[0] = u;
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

__global__ __launch_bounds__(128) void moe_w1_silu_kernel(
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

  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int row = blockIdx.x * 4 + wave;
  if (row >= N) return;

  const int e = unique_experts[u];
  const int start = expert_starts[u];
  const int end = expert_starts[u + 1];
  const int m_e = end - start;

  const int k_blocks = K >> 5;
  const size_t w_row_bytes = (size_t)(K >> 1);
  const size_t s_row_bytes = (size_t)k_blocks;
  const size_t e_w_base = (size_t)e * (size_t)(2 * N) * w_row_bytes;
  const size_t e_s_base = (size_t)e * (size_t)(2 * N) * s_row_bytes;

  const uint8_t *w_gate_row = w1 + e_w_base + (size_t)row * w_row_bytes;
  const uint8_t *w_up_row   = w1 + e_w_base + (size_t)(row + N) * w_row_bytes;
  const uint8_t *s_gate_row = w1_scale + e_s_base + (size_t)row * s_row_bytes;
  const uint8_t *s_up_row   = w1_scale + e_s_base + (size_t)(row + N) * s_row_bytes;

  if (m_e == 1) {
    const int slot = sorted_slots[start];
    const int tok = slot / top_k;
    const uint16_t *x_row = x + (size_t)tok * (size_t)K;

    float g_acc = 0.0f;
    float u_acc = 0.0f;
    for (int blk = lane; blk < k_blocks; blk += 32) {
      const uint4_t wg = *(const uint4_t *)(w_gate_row + (size_t)blk * 16);
      const uint4_t wu = *(const uint4_t *)(w_up_row   + (size_t)blk * 16);
      const float sg = e8m0_to_float(s_gate_row[blk]);
      const float su = e8m0_to_float(s_up_row[blk]);
      const uint4_t *ap = (const uint4_t *)(x_row + (size_t)blk * 32);
      const uint4_t a0 = ap[0], a1 = ap[1], a2 = ap[2], a3 = ap[3];
      g_acc += dot32_mxfp4_bf16(wg, a0, a1, a2, a3, sg);
      u_acc += dot32_mxfp4_bf16(wu, a0, a1, a2, a3, su);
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
    return;
  }

  for (int base = start; base < end; base += 4) {
    const int cnt = (end - base) < 4 ? (end - base) : 4;
    int slots[4];
    const uint16_t *x_ptrs[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int idx = base + (t < cnt ? t : 0);
      slots[t] = sorted_slots[idx];
      x_ptrs[t] = x + (size_t)(slots[t] / top_k) * (size_t)K;
    }

    float g_acc[4] = {0.f, 0.f, 0.f, 0.f};
    float u_acc[4] = {0.f, 0.f, 0.f, 0.f};

    for (int blk = lane; blk < k_blocks; blk += 32) {
      const uint4_t wg = *(const uint4_t *)(w_gate_row + (size_t)blk * 16);
      const uint4_t wu = *(const uint4_t *)(w_up_row   + (size_t)blk * 16);
      const float sg = e8m0_to_float(s_gate_row[blk]);
      const float su = e8m0_to_float(s_up_row[blk]);
      for (int t = 0; t < cnt; ++t) {
        const uint4_t *ap = (const uint4_t *)(x_ptrs[t] + (size_t)blk * 32);
        const uint4_t a0 = ap[0], a1 = ap[1], a2 = ap[2], a3 = ap[3];
        g_acc[t] += dot32_mxfp4_bf16(wg, a0, a1, a2, a3, sg);
        u_acc[t] += dot32_mxfp4_bf16(wu, a0, a1, a2, a3, su);
      }
    }
    for (int t = 0; t < cnt; ++t) {
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        g_acc[t] += __shfl_xor(g_acc[t], off, 32);
        u_acc[t] += __shfl_xor(u_acc[t], off, 32);
      }
      if (lane == 0) {
        float g = g_acc[t], uv = u_acc[t];
        if (apply_weight_on_input) {
          const float rw = topk_weights[slots[t]];
          g *= rw;
          uv *= rw;
        }
        const float val = (g / (1.0f + expf(-g))) * uv;
        const __bf16 out_b = __float2bfloat16(val);
        inter[(size_t)slots[t] * (size_t)N + (size_t)row] = *(const uint16_t *)&out_b;
      }
    }
  }
}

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
    int K,
    int N,
    int top_k,
    int apply_weight_on_input) {
  const int u = blockIdx.y;
  if (u >= num_unique[0]) return;

  const int wave = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int sub  = lane >> 3;
  const int bl   = lane & 7;
  const int k_row = blockIdx.x * 16 + wave * 4 + sub;
  if (k_row >= K) return;

  const int e = unique_experts[u];
  const int start = expert_starts[u];
  const int end = expert_starts[u + 1];
  const int m_e = end - start;

  const int n_blocks = N >> 5;
  const size_t w_row_bytes = (size_t)(N >> 1);
  const size_t s_row_bytes = (size_t)n_blocks;
  const uint8_t *w_row = w2 + ((size_t)e * (size_t)K + (size_t)k_row) * w_row_bytes;
  const uint8_t *s_row = w2_scale + ((size_t)e * (size_t)K + (size_t)k_row) * s_row_bytes;

  if (m_e == 1) {
    const int slot = sorted_slots[start];
    const int tok = slot / top_k;
    const uint16_t *in_row = inter + (size_t)slot * (size_t)N;

    float acc = 0.0f;
    for (int blk = bl; blk < n_blocks; blk += 8) {
      const uint4_t wp = *(const uint4_t *)(w_row + (size_t)blk * 16);
      const float sc = e8m0_to_float(s_row[blk]);
      const uint4_t *ap = (const uint4_t *)(in_row + (size_t)blk * 32);
      acc += dot32_mxfp4_bf16(wp, ap[0], ap[1], ap[2], ap[3], sc);
    }
    acc += __shfl_xor(acc, 4, 8);
    acc += __shfl_xor(acc, 2, 8);
    acc += __shfl_xor(acc, 1, 8);
    if (bl == 0) {
      const float w = apply_weight_on_input ? 1.0f : topk_weights[slot];
      atomicAdd(&accum[(size_t)tok * (size_t)K + (size_t)k_row], acc * w);
    }
    return;
  }

  for (int base = start; base < end; base += 4) {
    const int cnt = (end - base) < 4 ? (end - base) : 4;
    int slots[4];
    const uint16_t *in_ptrs[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int idx = base + (t < cnt ? t : 0);
      slots[t] = sorted_slots[idx];
      in_ptrs[t] = inter + (size_t)slots[t] * (size_t)N;
    }

    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int blk = bl; blk < n_blocks; blk += 8) {
      const uint4_t wp = *(const uint4_t *)(w_row + (size_t)blk * 16);
      const float sc = e8m0_to_float(s_row[blk]);
      for (int t = 0; t < cnt; ++t) {
        const uint4_t *ap = (const uint4_t *)(in_ptrs[t] + (size_t)blk * 32);
        acc[t] += dot32_mxfp4_bf16(wp, ap[0], ap[1], ap[2], ap[3], sc);
      }
    }
    for (int t = 0; t < cnt; ++t) {
      acc[t] += __shfl_xor(acc[t], 4, 8);
      acc[t] += __shfl_xor(acc[t], 2, 8);
      acc[t] += __shfl_xor(acc[t], 1, 8);
      if (bl == 0) {
        const int slot = slots[t];
        const int tok = slot / top_k;
        const float w = apply_weight_on_input ? 1.0f : topk_weights[slot];
        atomicAdd(&accum[(size_t)tok * (size_t)K + (size_t)k_row], acc[t] * w);
      }
    }
  }
}

__global__ __launch_bounds__(256) void moe_epilogue_cast_zero_kernel(
    float *__restrict__ accum,
    uint16_t *__restrict__ output,
    int total_elems) {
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
      moe_w1_silu_kernel, dim3((N + 3) / 4, max_U), dim3(128), 0, stream,
      reinterpret_cast<const uint16_t *>(x_ptr),
      reinterpret_cast<const uint8_t *>(w1_ptr),
      reinterpret_cast<const uint8_t *>(w1s_ptr),
      unique_experts, expert_starts, sorted_slots, num_unique,
      reinterpret_cast<const float *>(topk_weights_ptr),
      reinterpret_cast<uint16_t *>(inter_ptr),
      N, K, top_k, apply_weight_on_input);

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

PYBIND11_MODULE(radiance_mxfp4_moe, m) {
  m.doc() = "Radiance gfx1201 native fused MXFP4 W4A16 MoE kernel";
  m.def("launch_moe_silu", &launch_moe_silu, "Fused MXFP4 W4A16 MoE (gate+up+SiLU + down+accum)");
}
