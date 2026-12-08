# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Bytes, operations and the two ceilings of the roofline model for y = x @ W.T with M batch rows.

Every kernel must at least read W in its format once, read x and write y (both float16).
That minimum is what the achieved bandwidth below is measured against.
"""

import math

FP16 = 2


def weight_bytes(fmt: str, n: int, k: int, group_size: int = 128) -> int:
    if fmt == "int4":
        return n * k // 2 + n * (k // group_size) * FP16
    if fmt in ("fp16", "bf16"):
        return n * k * FP16
    raise ValueError(f"unknown weight format {fmt!r}")


def min_bytes(fmt: str, n: int, k: int, m: int, group_size: int = 128) -> int:
    return weight_bytes(fmt, n, k, group_size) + FP16 * m * k + FP16 * m * n


def flops(m: int, n: int, k: int) -> int:
    return 2 * m * n * k


def arithmetic_intensity(fmt: str, n: int, k: int, m: int, group_size: int = 128) -> float:
    """Floating point operations per byte of minimal DRAM traffic."""
    return flops(m, n, k) / min_bytes(fmt, n, k, m, group_size)


def gbs(nbytes: float, seconds: float) -> float:
    return nbytes / seconds / 1e9


def peak_bandwidth_gbs(memory_clock_khz: int, bus_width_bits: int) -> float:
    """Theoretical DRAM bandwidth from the device attributes: two transfers per memory clock."""
    return 2 * memory_clock_khz * 1e3 * bus_width_bits / 8 / 1e9


# FP32 lanes per SM, by compute capability (CUDA programming guide, arithmetic instruction throughput).
FP32_LANES_PER_SM = {
    (7, 0): 64,
    (7, 5): 64,
    (8, 0): 64,
    (8, 6): 128,
    (8, 7): 128,
    (8, 9): 128,
    (9, 0): 128,
    (10, 0): 128,
    (10, 3): 128,
    (12, 0): 128,
    (12, 1): 128,
}


def fp32_lanes_per_sm(major: int, minor: int) -> int | None:
    return FP32_LANES_PER_SM.get((major, minor))


def fp32_instructions_per_s(sm_count: int, lanes_per_sm: int, clock_khz: int) -> float:
    """FP32 instructions (FFMA, FADD or FMUL) per second over the whole GPU."""
    return sm_count * lanes_per_sm * clock_khz * 1e3


def fp32_peak_tflops(sm_count: int, lanes_per_sm: int, clock_khz: int) -> float:
    return 2 * fp32_instructions_per_s(sm_count, lanes_per_sm, clock_khz) / 1e12


def fused_fp32_instructions(m: int, n: int, k: int) -> float:
    """FP32 instructions the fused kernel issues: per weight one FADD to unpack it (shared by
    all batch rows), per weight and batch row one FFMA, per 8 weights and batch row one FFMA
    that applies the scale. Bitwise nibble-unpacking instructions are excluded here; on sm_80+
    architectures half of the 128 FP32 lanes share the unified INT32/FP32 datapath with those
    integer ops, so this pure-FP32 count is a lower bound on compute time."""
    return n * k * (1 + m * (1 + 1 / 8))


def memory_time_s(nbytes: float, peak_gbs: float) -> float:
    return nbytes / (peak_gbs * 1e9)


def fused_alu_time_s(m: int, n: int, k: int, instructions_per_s: float) -> float:
    return fused_fp32_instructions(m, n, k) / instructions_per_s


def predicted_crossover_batch(
    n: int, k: int, group_size: int, peak_gbs: float, instructions_per_s: float, max_m: int = 4096
) -> int | None:
    """Smallest batch at which the fused kernel's FP32 instruction time exceeds its memory time,
    i.e. where it should stop being bandwidth bound. None if not reached by max_m."""
    for m in range(1, max_m + 1):
        t_mem = memory_time_s(min_bytes("int4", n, k, m, group_size), peak_gbs)
        if fused_alu_time_s(m, n, k, instructions_per_s) > t_mem:
            return m
    return None


def weight_copies(weight_nbytes: int, l2_bytes: int, factor: float = 3.0, max_copies: int = 64) -> int:
    """How many copies of a weight to cycle through so that each launch reads from DRAM, not L2:
    together they must be at least `factor` times the L2 size."""
    if weight_nbytes <= 0:
        raise ValueError("weight size must be positive")
    return max(1, min(max_copies, math.ceil(factor * l2_bytes / weight_nbytes)))


def measured_crossover_batch(times_by_batch: dict[int, float], factor: float = 1.2) -> int | None:
    """First batch whose time is more than `factor` times the batch-1 time. In the bandwidth-bound
    regime the bytes, and so the time, hardly change with the batch."""
    if 1 not in times_by_batch:
        return None
    base = times_by_batch[1]
    for m in sorted(times_by_batch):
        if times_by_batch[m] > factor * base:
            return m
    return None
