// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Zuhal Karadavut

// Torch entry points. w4/ops.py appends this file to kernels.cuh and compiles both as one source
// with torch.utils.cpp_extension.load_inline. The declarations for the Python module are in
// binding.cpp.

#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/types.h>

#include <algorithm>
#include <cstdint>
#include <vector>

namespace {

bool aligned16(const at::Tensor& t) { return reinterpret_cast<std::uintptr_t>(t.data_ptr()) % 16 == 0; }

void check_weight(const at::Tensor& qweight, const at::Tensor& scales, int64_t K, int64_t group_size) {
  TORCH_CHECK(qweight.is_cuda() && scales.is_cuda(), "qweight and scales must be on the GPU");
  TORCH_CHECK(qweight.scalar_type() == at::kInt, "qweight must be int32");
  TORCH_CHECK(scales.scalar_type() == at::kHalf, "scales must be float16");
  TORCH_CHECK(qweight.dim() == 2 && scales.dim() == 2, "qweight and scales must be 2-D");
  TORCH_CHECK(qweight.is_contiguous() && scales.is_contiguous(), "qweight and scales must be contiguous");
  TORCH_CHECK(group_size > 0 && group_size % w4::kChunk == 0, "group_size must be a multiple of 32");
  TORCH_CHECK(K % group_size == 0, "K must be a multiple of group_size");
  TORCH_CHECK(qweight.size(1) * 8 == K, "qweight must have shape [N, K / 8]");
  TORCH_CHECK(scales.size(0) == qweight.size(0) && scales.size(1) == K / group_size,
              "scales must have shape [N, K / group_size]");
  TORCH_CHECK(aligned16(qweight), "qweight must be 16-byte aligned");
  TORCH_CHECK(K <= INT32_MAX && qweight.size(0) <= INT32_MAX, "shape too large");
}

}  // namespace

// y = x @ dequantize(qweight, scales).T, written into y. x [M, K] and y [M, N] are float16.
void w4_gemv(at::Tensor x, at::Tensor qweight, at::Tensor scales, at::Tensor y, int64_t group_size) {
  TORCH_CHECK(x.is_cuda() && y.is_cuda(), "x and y must be on the GPU");
  TORCH_CHECK(x.scalar_type() == at::kHalf && y.scalar_type() == at::kHalf, "x and y must be float16");
  TORCH_CHECK(x.dim() == 2 && y.dim() == 2, "x and y must be 2-D");
  TORCH_CHECK(x.is_contiguous() && y.is_contiguous(), "x and y must be contiguous");
  const int64_t M = x.size(0);
  const int64_t K = x.size(1);
  const int64_t N = qweight.size(0);
  check_weight(qweight, scales, K, group_size);
  TORCH_CHECK(y.size(0) == M && y.size(1) == N, "y must have shape [M, N]");
  TORCH_CHECK(aligned16(x), "x must be 16-byte aligned");
  TORCH_CHECK(x.device() == qweight.device() && x.device() == scales.device() && x.device() == y.device(),
              "all tensors must be on the same GPU");

  const c10::cuda::CUDAGuard guard(x.device());
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(x.device().index()).stream();
  const auto* xp = static_cast<const __half*>(x.data_ptr());
  const auto* qp = static_cast<const uint32_t*>(qweight.data_ptr());
  const auto* sp = static_cast<const __half*>(scales.data_ptr());
  auto* yp = static_cast<__half*>(y.data_ptr());
  for (int64_t m0 = 0; m0 < M; m0 += w4::kMaxBatch) {
    const int mb = static_cast<int>(std::min<int64_t>(w4::kMaxBatch, M - m0));
    C10_CUDA_CHECK(w4::launch_w4_gemv(xp + m0 * K, qp, sp, yp + m0 * N, mb, static_cast<int>(N),
                                      static_cast<int>(K), static_cast<int>(group_size), stream));
  }
}

// w = dequantize(qweight, scales) as float16 [N, K].
void w4_dequant(at::Tensor qweight, at::Tensor scales, at::Tensor w, int64_t group_size) {
  TORCH_CHECK(w.is_cuda() && w.scalar_type() == at::kHalf && w.dim() == 2 && w.is_contiguous(),
              "w must be a contiguous float16 GPU tensor");
  const int64_t N = w.size(0);
  const int64_t K = w.size(1);
  check_weight(qweight, scales, K, group_size);
  TORCH_CHECK(qweight.size(0) == N, "w must have shape [N, K]");
  TORCH_CHECK(aligned16(w), "w must be 16-byte aligned");
  const c10::cuda::CUDAGuard guard(w.device());
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(w.device().index()).stream();
  C10_CUDA_CHECK(w4::launch_w4_dequant(static_cast<const uint32_t*>(qweight.data_ptr()),
                                       static_cast<const __half*>(scales.data_ptr()), static_cast<__half*>(w.data_ptr()),
                                       static_cast<int>(N), static_cast<int>(K), static_cast<int>(group_size), stream));
}

// Reads all of buf once. sink is an int32 tensor with at least one element.
void read_bandwidth(at::Tensor buf, at::Tensor sink, int64_t blocks, int64_t threads) {
  TORCH_CHECK(buf.is_cuda() && buf.is_contiguous() && aligned16(buf), "buf must be a contiguous, aligned GPU tensor");
  TORCH_CHECK(sink.is_cuda() && sink.scalar_type() == at::kInt && sink.numel() >= 1, "sink must be an int32 GPU tensor");
  const size_t nbytes = static_cast<size_t>(buf.numel()) * buf.element_size();
  TORCH_CHECK(nbytes % 16 == 0, "buf size must be a multiple of 16 bytes");
  const c10::cuda::CUDAGuard guard(buf.device());
  const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(buf.device().index()).stream();
  C10_CUDA_CHECK(w4::launch_read(buf.data_ptr(), nbytes, static_cast<uint32_t*>(sink.data_ptr()),
                                 static_cast<int>(blocks), static_cast<int>(threads), stream));
}

// [cc major, cc minor, SMs, SM clock kHz, memory clock kHz, memory bus bits, L2 bytes, max threads per SM].
// A value the driver does not report is 0.
std::vector<int64_t> device_info(int64_t device) {
  const int d = static_cast<int>(device);
  return {
      w4::device_attribute(cudaDevAttrComputeCapabilityMajor, d),
      w4::device_attribute(cudaDevAttrComputeCapabilityMinor, d),
      w4::device_attribute(cudaDevAttrMultiProcessorCount, d),
      w4::device_attribute(cudaDevAttrClockRate, d),
      w4::device_attribute(cudaDevAttrMemoryClockRate, d),
      w4::device_attribute(cudaDevAttrGlobalMemoryBusWidth, d),
      w4::device_attribute(cudaDevAttrL2CacheSize, d),
      w4::device_attribute(cudaDevAttrMaxThreadsPerMultiProcessor, d),
  };
}

// Per kernel: registers per thread, local bytes per thread (spills), static shared bytes.
// Order: w4_gemv_kernel<1, 2, 4, 8, 16, 32>, w4_dequant_kernel, read_kernel.
std::vector<int64_t> kernel_info() {
  std::vector<int64_t> out;
  int a[3];
  auto add = [&]() {
    for (int v : a) out.push_back(v);
  };
  w4::kernel_attributes(w4::w4_gemv_kernel<1>, a);
  add();
  w4::kernel_attributes(w4::w4_gemv_kernel<2>, a);
  add();
  w4::kernel_attributes(w4::w4_gemv_kernel<4>, a);
  add();
  w4::kernel_attributes(w4::w4_gemv_kernel<8>, a);
  add();
  w4::kernel_attributes(w4::w4_gemv_kernel<16>, a);
  add();
  w4::kernel_attributes(w4::w4_gemv_kernel<32>, a);
  add();
  w4::kernel_attributes(w4::w4_dequant_kernel, a);
  add();
  w4::kernel_attributes(w4::read_kernel, a);
  add();
  return out;
}
