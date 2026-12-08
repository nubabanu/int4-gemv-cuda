// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Zuhal Karadavut

// Declarations of the functions in binding.cu. load_inline puts #include <torch/extension.h> in front
// of this and generates the Python bindings after it.
#include <cstdint>
#include <vector>

void w4_gemv(at::Tensor x, at::Tensor qweight, at::Tensor scales, at::Tensor y, int64_t group_size);
void w4_dequant(at::Tensor qweight, at::Tensor scales, at::Tensor w, int64_t group_size);
void read_bandwidth(at::Tensor buf, at::Tensor sink, int64_t blocks, int64_t threads);
std::vector<int64_t> device_info(int64_t device);
std::vector<int64_t> kernel_info();
