// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Zuhal Karadavut

// 4-bit weight-only GEMV/GEMM for LLM decode, and two helpers (a dequantizer and a read kernel).
//
// Weight format (the same as w4/quant.py): W is [N, K]; per row, groups of G columns share one
// float16 scale s; a weight is stored as q = 0..15 and means (q - 8) * s. Eight values of one row
// are packed into one 32-bit word, column 8 * j + i in bits 4 * i .. 4 * i + 3 of word j.
//
// This file does not use torch, so CI can compile it with nvcc alone. binding.cu is appended to
// it (w4/ops.py joins the two files into one source).

#ifndef W4_KERNELS_CUH
#define W4_KERNELS_CUH

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace w4 {

constexpr int kWarp = 32;
constexpr int kChunk = 32;          // 4-bit weights in one 128-bit load
constexpr int kWordsPerChunk = 4;   // 32-bit words in one 128-bit load
constexpr int kFusedThreads = 128;  // 4 warps per block
constexpr int kRowsPerBlock = 2;    // output features per block
constexpr int kMaxBatch = 32;       // batch rows per launch; the host loops over larger batches

// q - 8 as an exact float for the 4-bit value in bits 4 * i .. 4 * i + 3 of w.
// 0x4B000000 is the float 2^23. Putting q into the low mantissa bits gives 2^23 + q exactly, and
// subtracting 2^23 + 8 leaves q - 8 exactly: one LOP3 and one FADD, no int-to-float conversion.
__device__ __forceinline__ float nibble_minus_8(uint32_t w, int i) {
  return __uint_as_float(((w >> (4 * i)) & 0xFu) | 0x4B000000u) - 8388616.0f;
}

__device__ __forceinline__ uint32_t word_of(const uint4& v, int j) {
  return j == 0 ? v.x : j == 1 ? v.y : j == 2 ? v.z : v.w;
}

// The two float16 values in a 32-bit word (the lower address in the low 16 bits) as floats.
__device__ __forceinline__ void half2_bits_to_float(uint32_t w, float& lo, float& hi) {
  lo = __half2float(__ushort_as_half(static_cast<unsigned short>(w & 0xFFFFu)));
  hi = __half2float(__ushort_as_half(static_cast<unsigned short>(w >> 16)));
}

// Eight float16 values with one 128-bit load, converted to float.
__device__ __forceinline__ void load_half8(const __half* p, float (&v)[8]) {
  const uint4 raw = __ldg(reinterpret_cast<const uint4*>(p));
  half2_bits_to_float(raw.x, v[0], v[1]);
  half2_bits_to_float(raw.y, v[2], v[3]);
  half2_bits_to_float(raw.z, v[4], v[5]);
  half2_bits_to_float(raw.w, v[6], v[7]);
}

// Two floats rounded to float16 and packed into one 32-bit word, the first in the low 16 bits.
__device__ __forceinline__ uint32_t float2_to_half2_bits(float lo, float hi) {
  return static_cast<uint32_t>(__half_as_ushort(__float2half_rn(lo))) |
         (static_cast<uint32_t>(__half_as_ushort(__float2half_rn(hi))) << 16);
}

// y[m, n] = sum_k x[m, k] * (q[n, k] - 8) * s[n, k / G], for m < M <= MT, rounded to float16.
//
// One block computes kRowsPerBlock rows of y for all M batch rows. Its 128 threads split K:
// thread t reads the 128-bit chunks t, t + 128, ... of each row (32 weights per chunk), so one
// warp reads 512 consecutive bytes of a row per step. A chunk never crosses a group (G is a
// multiple of 32), so it needs one scale. Per 32-bit word and batch row the thread forms
// d = sum (q - 8) * x and adds s * d to its accumulator. x is read with 128-bit loads through
// the read-only cache; every block on an SM reads the same x, so it stays in L1 and L2.
// At the end the 32 lanes are summed with shuffles, then the 4 warps through shared memory.
// w4/quant.py:kernel_order_gemv does the same arithmetic in the same order in NumPy.
template <int MT>
__global__ void __launch_bounds__(kFusedThreads)
    w4_gemv_kernel(const __half* __restrict__ x, const uint4* __restrict__ qweight,
                   const __half* __restrict__ scales, __half* __restrict__ y, int M, int N, int K,
                   int group_size) {
  const int chunks = K / kChunk;
  const int groups = K / group_size;
  const int row0 = blockIdx.x * kRowsPerBlock;

  const uint4* wrow[kRowsPerBlock];
  const __half* srow[kRowsPerBlock];
#pragma unroll
  for (int r = 0; r < kRowsPerBlock; ++r) {
    const int row = min(row0 + r, N - 1);  // a row past N reads row N - 1 and is not written
    wrow[r] = qweight + static_cast<size_t>(row) * chunks;
    srow[r] = scales + static_cast<size_t>(row) * groups;
  }

  float acc[kRowsPerBlock][MT];
#pragma unroll
  for (int r = 0; r < kRowsPerBlock; ++r) {
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[r][m] = 0.0f;
  }

  for (int c = threadIdx.x; c < chunks; c += kFusedThreads) {
    const int g = (c * kChunk) / group_size;
    uint4 wq[kRowsPerBlock];
    float s[kRowsPerBlock];
#pragma unroll
    for (int r = 0; r < kRowsPerBlock; ++r) {
      wq[r] = __ldg(wrow[r] + c);
      s[r] = __half2float(srow[r][g]);
    }
    const __half* xc = x + static_cast<size_t>(c) * kChunk;

#pragma unroll
    for (int j = 0; j < kWordsPerChunk; ++j) {
      float wf[kRowsPerBlock][8];
#pragma unroll
      for (int r = 0; r < kRowsPerBlock; ++r) {
        const uint32_t word = word_of(wq[r], j);
#pragma unroll
        for (int i = 0; i < 8; ++i) wf[r][i] = nibble_minus_8(word, i);
      }
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        if (m < M) {
          float xv[8];
          load_half8(xc + static_cast<size_t>(m) * K + 8 * j, xv);
#pragma unroll
          for (int r = 0; r < kRowsPerBlock; ++r) {
            float d = wf[r][0] * xv[0];
#pragma unroll
            for (int i = 1; i < 8; ++i) d = fmaf(wf[r][i], xv[i], d);
            acc[r][m] = fmaf(s[r], d, acc[r][m]);
          }
        }
      }
    }
  }

  __shared__ float partial[kFusedThreads / kWarp][kRowsPerBlock][MT];
  const int lane = threadIdx.x % kWarp;
  const int warp = threadIdx.x / kWarp;
#pragma unroll
  for (int r = 0; r < kRowsPerBlock; ++r) {
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      float v = acc[r][m];
#pragma unroll
      for (int offset = kWarp / 2; offset > 0; offset /= 2) v += __shfl_xor_sync(0xffffffffu, v, offset);
      if (lane == 0) partial[warp][r][m] = v;
    }
  }
  __syncthreads();
  for (int idx = threadIdx.x; idx < kRowsPerBlock * MT; idx += kFusedThreads) {
    const int r = idx / MT;
    const int m = idx % MT;
    const int row = row0 + r;
    if (m < M && row < N) {
      float v = partial[0][r][m];
#pragma unroll
      for (int w = 1; w < kFusedThreads / kWarp; ++w) v += partial[w][r][m];
      y[static_cast<size_t>(m) * N + row] = __float2half_rn(v);
    }
  }
}

// The first step of the naive path: write W as float16, w[n, k] = half((q - 8) * s).
// One thread per 32 weights: one 128-bit load, four 128-bit stores.
__global__ void w4_dequant_kernel(const uint4* __restrict__ qweight, const __half* __restrict__ scales,
                                  __half* __restrict__ w, int N, int K, int group_size) {
  const int chunks = K / kChunk;
  const int groups = K / group_size;
  const size_t total = static_cast<size_t>(N) * chunks;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += stride) {
    const size_t row = idx / chunks;
    const int c = static_cast<int>(idx % chunks);
    const uint4 wq = __ldg(qweight + idx);
    const float s = __half2float(scales[row * groups + (c * kChunk) / group_size]);
    uint4* out = reinterpret_cast<uint4*>(w + row * K + static_cast<size_t>(c) * kChunk);
#pragma unroll
    for (int j = 0; j < kWordsPerChunk; ++j) {
      const uint32_t word = word_of(wq, j);
      out[j] = make_uint4(float2_to_half2_bits(nibble_minus_8(word, 0) * s, nibble_minus_8(word, 1) * s),
                          float2_to_half2_bits(nibble_minus_8(word, 2) * s, nibble_minus_8(word, 3) * s),
                          float2_to_half2_bits(nibble_minus_8(word, 4) * s, nibble_minus_8(word, 5) * s),
                          float2_to_half2_bits(nibble_minus_8(word, 6) * s, nibble_minus_8(word, 7) * s));
    }
  }
}

// Reads n 128-bit words once and does nothing else, to measure the read bandwidth a plain
// streaming kernel reaches. The store happens only for one hash value, so the loads stay.
__global__ void read_kernel(const uint4* __restrict__ p, size_t n, uint32_t* __restrict__ sink) {
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  uint32_t a = 0;
  for (; i + 3 * stride < n; i += 4 * stride) {
    const uint4 v0 = __ldg(p + i);
    const uint4 v1 = __ldg(p + i + stride);
    const uint4 v2 = __ldg(p + i + 2 * stride);
    const uint4 v3 = __ldg(p + i + 3 * stride);
    a ^= v0.x ^ v0.y ^ v0.z ^ v0.w ^ v1.x ^ v1.y ^ v1.z ^ v1.w;
    a ^= v2.x ^ v2.y ^ v2.z ^ v2.w ^ v3.x ^ v3.y ^ v3.z ^ v3.w;
  }
  for (; i < n; i += stride) {
    const uint4 v = __ldg(p + i);
    a ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (a == 0x9E3779B9u) sink[0] = a;
}

inline int batch_template(int m) {
  return m <= 1 ? 1 : m <= 2 ? 2 : m <= 4 ? 4 : m <= 8 ? 8 : m <= 16 ? 16 : 32;
}

// M <= kMaxBatch. x [M, K], y [M, N], both row-major float16; qweight [N, K / 8] words; scales [N, K / G].
inline cudaError_t launch_w4_gemv(const __half* x, const uint32_t* qweight, const __half* scales, __half* y,
                                  int M, int N, int K, int group_size, cudaStream_t stream) {
  if (M <= 0 || N <= 0) return cudaSuccess;
  if (M > kMaxBatch || K % group_size != 0 || group_size % kChunk != 0) return cudaErrorInvalidValue;
  const dim3 grid((N + kRowsPerBlock - 1) / kRowsPerBlock);
  const dim3 block(kFusedThreads);
  const uint4* q = reinterpret_cast<const uint4*>(qweight);
  switch (batch_template(M)) {
    case 1: w4_gemv_kernel<1><<<grid, block, 0, stream>>>(x, q, scales, y, M, N, K, group_size); break;
    case 2: w4_gemv_kernel<2><<<grid, block, 0, stream>>>(x, q, scales, y, M, N, K, group_size); break;
    case 4: w4_gemv_kernel<4><<<grid, block, 0, stream>>>(x, q, scales, y, M, N, K, group_size); break;
    case 8: w4_gemv_kernel<8><<<grid, block, 0, stream>>>(x, q, scales, y, M, N, K, group_size); break;
    case 16: w4_gemv_kernel<16><<<grid, block, 0, stream>>>(x, q, scales, y, M, N, K, group_size); break;
    default: w4_gemv_kernel<32><<<grid, block, 0, stream>>>(x, q, scales, y, M, N, K, group_size); break;
  }
  return cudaGetLastError();
}

inline cudaError_t launch_w4_dequant(const uint32_t* qweight, const __half* scales, __half* w, int N, int K,
                                     int group_size, cudaStream_t stream) {
  if (N <= 0) return cudaSuccess;
  if (K % group_size != 0 || group_size % kChunk != 0) return cudaErrorInvalidValue;
  const size_t total = static_cast<size_t>(N) * (K / kChunk);
  const int threads = 256;
  const size_t want = (total + threads - 1) / threads;
  const unsigned int blocks = static_cast<unsigned int>(want < 1048576 ? want : 1048576);
  w4_dequant_kernel<<<blocks, threads, 0, stream>>>(reinterpret_cast<const uint4*>(qweight), scales, w, N, K,
                                                     group_size);
  return cudaGetLastError();
}

inline cudaError_t launch_read(const void* p, size_t nbytes, uint32_t* sink, int blocks, int threads,
                               cudaStream_t stream) {
  read_kernel<<<blocks, threads, 0, stream>>>(static_cast<const uint4*>(p), nbytes / 16, sink);
  return cudaGetLastError();
}

inline int device_attribute(cudaDeviceAttr attr, int device) {
  int value = 0;
  if (cudaDeviceGetAttribute(&value, attr, device) != cudaSuccess) {
    cudaGetLastError();
    return 0;
  }
  return value;
}

// Registers per thread, local memory per thread (non-zero means spills) and static shared memory.
template <typename Kernel>
inline void kernel_attributes(Kernel kernel, int (&out)[3]) {
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, kernel) != cudaSuccess) {
    cudaGetLastError();
    out[0] = out[1] = out[2] = -1;
    return;
  }
  out[0] = a.numRegs;
  out[1] = static_cast<int>(a.localSizeBytes);
  out[2] = static_cast<int>(a.sharedSizeBytes);
}

}  // namespace w4

#endif  // W4_KERNELS_CUH
