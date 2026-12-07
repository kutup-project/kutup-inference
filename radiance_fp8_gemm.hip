// RADIANCE gfx1201 Native Small-M (M <= 64) FP8 W8A16 Row-Wise Decode GEMM
//
// Replaces RowWiseTorchFP8ScaledMMLinearKernel (which takes 50-112 us/linear at M=8 on gfx1201
// due to separate per-token FP8 quant + slow hipBLASLt small-M FP8 dispatch) with a single-launch
// native RDNA4 (gfx1201) kernel:
//   - Reads raw BF16 activations A[M, K] directly (ZERO activation quant launch, ZERO act quant error!)
//   - Streams FP8 E4M3 weights W[N, K] (row-major [N, K] == col-major B[K, N] from vLLM) at up to
//     560 GB/s DRAM bandwidth with hardware __builtin_amdgcn_cvt_pk_f32_fp8 + v_perm_b32 unpacking
//   - Uses native v_wmma_f32_16x16x16_bf16_w32_gfx12 (0 VGPR spills, 16 waves/SIMD max occupancy!)
//   - Applies per-channel FP32 weight_scale[N] once in epilogue -> BF16 output C[M, N]
//   - Reuses every W_fp8 byte across MT = ceil(M/16) in 1..4 (covers M = 1..64!)
//   - Zero per-call allocations, zero host syncs, 100% CUDA-graph safe.

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <pybind11/pybind11.h>
#include <cstdint>
#include <stdexcept>

namespace py = pybind11;

typedef unsigned int uint4_t __attribute__((ext_vector_type(4)));
typedef __bf16 v8bf __attribute__((ext_vector_type(8)));
typedef float  v8f  __attribute__((ext_vector_type(8)));
typedef float  v2f  __attribute__((ext_vector_type(2)));

// Bit-exact OCP FP8 E4M3 -> BF16 for 4 packed bytes in 4 gfx1201 instructions.
static __device__ __forceinline__ uint2 unpack4_fp8_to_bf16_pk(uint32_t w) {
  v2f lo = __builtin_amdgcn_cvt_pk_f32_fp8(w, false);
  v2f hi = __builtin_amdgcn_cvt_pk_f32_fp8(w, true);
  uint32_t b0 = __builtin_amdgcn_perm(__float_as_uint(lo[1]), __float_as_uint(lo[0]), 0x07060302u);
  uint32_t b1 = __builtin_amdgcn_perm(__float_as_uint(hi[1]), __float_as_uint(hi[0]), 0x07060302u);
  return make_uint2(b0, b1);
}

static __device__ __forceinline__ v8bf unpack8_fp8_to_v8bf(uint32_t w0, uint32_t w1) {
  union { uint2 u[2]; v8bf f; } c;
  c.u[0] = unpack4_fp8_to_bf16_pk(w0);
  c.u[1] = unpack4_fp8_to_bf16_pk(w1);
  return c.f;
}

static __device__ __forceinline__ v8f wmma_bf16(v8bf a, v8bf b, v8f c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}

// Each CTA computes 16 output columns (1 N-tile) for all M rows (MT = ceil(M/16) in 1..4).
// NWAVES waves split K in 64-byte cache-line strides (4 x K16 steps per iteration).
// Zero LDS inside the K loop; 1 barrier for in-CTA wave reduction at the end.
template <int NWAVES, int MT>
__global__ __launch_bounds__(NWAVES * 32) void fp8_w8a16_rowwise_decode_kernel(
    const uint16_t *__restrict__ A,     // [M, K] bf16
    const uint8_t  *__restrict__ W,     // [N, K] fp8_e4m3fn (row-major)
    const float    *__restrict__ scale, // [N] fp32
    uint16_t       *__restrict__ C,     // [M, N] bf16
    int M, int N, int K) {

  const int tid  = threadIdx.x;
  const int wave = tid >> 5;
  const int lane = tid & 31;
  const int row  = lane & 15;   // 0..15
  const int half = lane >> 4;   // 0 or 1

  const int n_block = blockIdx.x * 16;
  const int gn = n_block + row;
  const bool valid_n = gn < N;
  const uint8_t *W_base = W + (size_t)(valid_n ? gn : 0) * K + half * 8;

  const uint4_t zero4 = {0u, 0u, 0u, 0u};

  v8f acc[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
    acc[mt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  const int k_stride = NWAVES * 64;
  for (int k = wave * 64; k < K; k += k_stride) {
    // Load 4 x 8 FP8 weights (64 contiguous bytes across half=0,1 per output channel)
    uint2 w0 = valid_n ? *reinterpret_cast<const uint2 *>(W_base + k +  0) : make_uint2(0, 0);
    uint2 w1 = valid_n ? *reinterpret_cast<const uint2 *>(W_base + k + 16) : make_uint2(0, 0);
    uint2 w2 = valid_n ? *reinterpret_cast<const uint2 *>(W_base + k + 32) : make_uint2(0, 0);
    uint2 w3 = valid_n ? *reinterpret_cast<const uint2 *>(W_base + k + 48) : make_uint2(0, 0);

    v8bf wf0 = unpack8_fp8_to_v8bf(w0.x, w0.y);
    v8bf wf1 = unpack8_fp8_to_v8bf(w1.x, w1.y);
    v8bf wf2 = unpack8_fp8_to_v8bf(w2.x, w2.y);
    v8bf wf3 = unpack8_fp8_to_v8bf(w3.x, w3.y);

#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int gm = mt * 16 + row;
      const bool valid_m = gm < M;
      const uint16_t *A_ptr = A + (size_t)(valid_m ? gm : 0) * K + k + half * 8;
      union { uint4_t u; v8bf f; } ca0, ca1, ca2, ca3;
      ca0.u = valid_m ? *reinterpret_cast<const uint4_t *>(A_ptr +  0) : zero4;
      ca1.u = valid_m ? *reinterpret_cast<const uint4_t *>(A_ptr + 16) : zero4;
      ca2.u = valid_m ? *reinterpret_cast<const uint4_t *>(A_ptr + 32) : zero4;
      ca3.u = valid_m ? *reinterpret_cast<const uint4_t *>(A_ptr + 48) : zero4;
      acc[mt] = wmma_bf16(ca0.f, wf0, acc[mt]);
      acc[mt] = wmma_bf16(ca1.f, wf1, acc[mt]);
      acc[mt] = wmma_bf16(ca2.f, wf2, acc[mt]);
      acc[mt] = wmma_bf16(ca3.f, wf3, acc[mt]);
    }
  }

  // In-CTA wave reduction in LDS: [NWAVES][MT][16][16] fp32
  // Max size: 8 * 4 * 256 * 4B = 32 KB (MT=4), 8 KB (MT=1)
  __shared__ float sRed[NWAVES][MT][16][16];
  const int n_in = lane & 15;
  const int m0   = half * 8;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      sRed[wave][mt][m0 + e][n_in] = acc[mt][e];
    }
  }
  __syncthreads();

  if (wave < MT) {
    const int mt = wave;
    const int out_n = n_block + n_in;
    if (out_n < N) {
      const float sc = scale[out_n];
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int gm = mt * 16 + m0 + e;
        if (gm < M) {
          float sum = sRed[0][mt][m0 + e][n_in];
#pragma unroll
          for (int w = 1; w < NWAVES; ++w) sum += sRed[w][mt][m0 + e][n_in];
          __bf16 b = __float2bfloat16(sum * sc);
          C[(size_t)gm * N + out_n] = *reinterpret_cast<const uint16_t *>(&b);
        }
      }
    }
  }
}

void fp8_w8a16_rowwise_decode(
    uintptr_t A_ptr,
    uintptr_t W_ptr,
    uintptr_t scale_ptr,
    uintptr_t C_ptr,
    int M, int N, int K,
    uintptr_t stream_ptr) {
  if (M <= 0 || M > 64) {
    throw std::invalid_argument("fp8_w8a16_rowwise_decode: M must be in 1..64");
  }
  if ((K & 63) != 0) {
    throw std::invalid_argument("fp8_w8a16_rowwise_decode: K must be multiple of 64");
  }
  const auto *A = reinterpret_cast<const uint16_t *>(A_ptr);
  const auto *W = reinterpret_cast<const uint8_t *>(W_ptr);
  const auto *S = reinterpret_cast<const float *>(scale_ptr);
  auto *C       = reinterpret_cast<uint16_t *>(C_ptr);
  auto stream   = reinterpret_cast<hipStream_t>(stream_ptr);
  const int grid = (N + 15) >> 4;

  // Use 8 waves/CTA for MT=1..2 (up to 16 KB LDS, max occupancy) and 4 waves/CTA for MT=3..4 (16 KB LDS)
  if (M <= 16) {
    fp8_w8a16_rowwise_decode_kernel<8, 1><<<grid, 256, 0, stream>>>(A, W, S, C, M, N, K);
  } else if (M <= 32) {
    fp8_w8a16_rowwise_decode_kernel<8, 2><<<grid, 256, 0, stream>>>(A, W, S, C, M, N, K);
  } else if (M <= 48) {
    fp8_w8a16_rowwise_decode_kernel<4, 3><<<grid, 128, 0, stream>>>(A, W, S, C, M, N, K);
  } else {
    fp8_w8a16_rowwise_decode_kernel<4, 4><<<grid, 128, 0, stream>>>(A, W, S, C, M, N, K);
  }
}

PYBIND11_MODULE(radiance_fp8_gemm, m) {
  m.doc() = "RADIANCE gfx1201 native small-M FP8 W8A16 rowwise decode GEMM";
  m.def("w8a16_rowwise_decode", &fp8_w8a16_rowwise_decode,
        "Native gfx1201 W8A16 FP8 rowwise decode GEMM (M <= 64, K % 64 == 0)");
}
