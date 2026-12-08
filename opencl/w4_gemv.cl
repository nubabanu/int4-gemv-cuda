// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Zuhal Karadavut

// OpenCL port of the arithmetic in w4/csrc/kernels.cuh and w4/quant.py.
// This is not a CUDA kernel. q is 0..15 and means (q - 8) * scale. Eight values
// of one row sit in one 32-bit word, column 8 * j + i in bits 4 * i .. 4 * i + 3.
// A group of group_size columns shares one float16 scale. The dot product
// accumulates in float32 and is rounded to float16 once at the store.
// A chunk is 32 weights (one 128-bit load) and never crosses a group, because
// group_size is a multiple of 32.

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

inline float nibble_minus_8(uint w, int i) {
    return as_float(((w >> (4 * i)) & 0xFu) | 0x4B000000u) - 8388616.0f;
}

inline float half_bits_to_float(ushort bits) {
    return (float)as_half(bits);
}

// Eight float16 values in one 128-bit word. The lower address is in the low 16 bits.
inline float dot8(uint word, uint4 xv) {
    float x0 = half_bits_to_float((ushort)(xv.x & 0xFFFFu));
    float x1 = half_bits_to_float((ushort)(xv.x >> 16));
    float x2 = half_bits_to_float((ushort)(xv.y & 0xFFFFu));
    float x3 = half_bits_to_float((ushort)(xv.y >> 16));
    float x4 = half_bits_to_float((ushort)(xv.z & 0xFFFFu));
    float x5 = half_bits_to_float((ushort)(xv.z >> 16));
    float x6 = half_bits_to_float((ushort)(xv.w & 0xFFFFu));
    float x7 = half_bits_to_float((ushort)(xv.w >> 16));
    float d = nibble_minus_8(word, 0) * x0;
    d = fma(nibble_minus_8(word, 1), x1, d);
    d = fma(nibble_minus_8(word, 2), x2, d);
    d = fma(nibble_minus_8(word, 3), x3, d);
    d = fma(nibble_minus_8(word, 4), x4, d);
    d = fma(nibble_minus_8(word, 5), x5, d);
    d = fma(nibble_minus_8(word, 6), x6, d);
    d = fma(nibble_minus_8(word, 7), x7, d);
    return d;
}

inline uint word_of(uint4 v, int j) {
    if (j == 0)
        return v.x;
    if (j == 1)
        return v.y;
    if (j == 2)
        return v.z;
    return v.w;
}

// Every thread in the group must call this. The trailing barrier keeps the next
// call from overwriting red[0] before the other threads have read it.
inline float workgroup_sum(__local float *red, float value, int tid) {
    red[tid] = value;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (tid < stride)
            red[tid] += red[tid + stride];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float out = red[0];
    barrier(CLK_LOCAL_MEM_FENCE);
    return out;
}

// 128 threads, two output rows. Thread t reads 128-bit chunks t, t + 128, ...
// of each row (32 weights). Same per-word fma order as w4_gemv_kernel in kernels.cuh.
__kernel __attribute__((reqd_work_group_size(128, 1, 1)))
void w4_gemv_fused(__global const uint *x, __global const uint *qweight,
                   __global const half *scales, __global half *y, int M, int N, int K,
                   int group_size) {
    const int tid = get_local_id(0);
    const int row0 = get_group_id(0) * 2;
    const int row1 = row0 + 1;
    const int chunks = K >> 5;
    const int groups = K / group_size;
    const int words_per_row = K >> 3;
    const int live0 = row0 < N;
    const int live1 = row1 < N;
    __local float red0[128];
    __local float red1[128];

    for (int m = 0; m < M; ++m) {
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        uint4 w0 = (uint4)(0, 0, 0, 0);
        uint4 w1 = (uint4)(0, 0, 0, 0);
        float s0 = 0.0f;
        float s1 = 0.0f;
        for (int c = tid; c < chunks; c += 128) {
            const int g = (c << 5) / group_size;
            if (live0) {
                w0 = vload4(0, qweight + (size_t)row0 * (size_t)words_per_row + (size_t)c * 4);
                s0 = vload_half(0, scales + (size_t)row0 * (size_t)groups + (size_t)g);
            }
            if (live1) {
                w1 = vload4(0, qweight + (size_t)row1 * (size_t)words_per_row + (size_t)c * 4);
                s1 = vload_half(0, scales + (size_t)row1 * (size_t)groups + (size_t)g);
            }
            for (int j = 0; j < 4; ++j) {
                // 8 halves = 4 uints. The half index is a multiple of 8, so the uint index is a multiple of 4.
                const size_t half_index = (size_t)m * (size_t)K + (size_t)c * 32 + (size_t)j * 8;
                const uint4 xv = vload4(0, x + (half_index >> 1));
                if (live0)
                    acc0 = fma(s0, dot8(word_of(w0, j), xv), acc0);
                if (live1)
                    acc1 = fma(s1, dot8(word_of(w1, j), xv), acc1);
            }
        }
        acc0 = workgroup_sum(red0, acc0, tid);
        acc1 = workgroup_sum(red1, acc1, tid);
        if (tid == 0) {
            if (live0)
                vstore_half(acc0, (size_t)m * (size_t)N + (size_t)row0, y);
            if (live1)
                vstore_half(acc1, (size_t)m * (size_t)N + (size_t)row1, y);
        }
    }
}

// One work-item per output element, same per-word arithmetic, no split of K.
__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void w4_gemv_naive(__global const uint *x, __global const uint *qweight,
                   __global const half *scales, __global half *y, int M, int N, int K,
                   int group_size) {
    const int idx = get_global_id(0);
    const int total = M * N;
    if (idx >= total)
        return;
    const int m = idx / N;
    const int row = idx - m * N;
    const int chunks = K >> 5;
    const int groups = K / group_size;
    const int words_per_row = K >> 3;
    float acc = 0.0f;
    for (int c = 0; c < chunks; ++c) {
        const int g = (c << 5) / group_size;
        const float s = vload_half(0, scales + (size_t)row * (size_t)groups + (size_t)g);
        const uint4 wq = vload4(0, qweight + (size_t)row * (size_t)words_per_row + (size_t)c * 4);
        for (int j = 0; j < 4; ++j) {
            const size_t half_index = (size_t)m * (size_t)K + (size_t)c * 32 + (size_t)j * 8;
            const uint4 xv = vload4(0, x + (half_index >> 1));
            acc = fma(s, dot8(word_of(wq, j), xv), acc);
        }
    }
    vstore_half(acc, (size_t)m * (size_t)N + (size_t)row, y);
}
