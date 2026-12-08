# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

import pytest

from w4 import gpus, roofline


def test_bytes_of_a_4096_square_layer() -> None:
    n = k = 4096
    # 4 bits per weight, plus one float16 scale per 128 weights
    assert roofline.weight_bytes("int4", n, k, 128) == 8_388_608 + 262_144
    assert roofline.weight_bytes("fp16", n, k) == 33_554_432
    # batch 1: x is 4096 float16 values, y is 4096 float16 values
    assert roofline.min_bytes("int4", n, k, 1, 128) == 8_388_608 + 262_144 + 8192 + 8192
    assert roofline.weight_bytes("int4", n, k, 128) / (n * k) == pytest.approx(0.515625)


def test_flops_and_intensity() -> None:
    assert roofline.flops(1, 4096, 4096) == 2 * 4096 * 4096
    ai = roofline.arithmetic_intensity("int4", 4096, 4096, 1, 128)
    assert ai == pytest.approx(2 * 4096 * 4096 / (8_388_608 + 262_144 + 16384))
    assert 3.8 < ai < 3.9
    assert roofline.arithmetic_intensity("fp16", 4096, 4096, 1) == pytest.approx(1.0, rel=1e-3)
    # x and y grow with the batch too, so the intensity grows a little slower than the batch
    assert 0.9 * 32 * ai < roofline.arithmetic_intensity("int4", 4096, 4096, 32, 128) < 32 * ai


def test_unknown_format() -> None:
    with pytest.raises(ValueError):
        roofline.weight_bytes("int3", 8, 8)


def test_bandwidth_units() -> None:
    assert roofline.gbs(1e9, 1.0) == 1.0
    assert roofline.gbs(8_388_608, 1e-3) == pytest.approx(8.388608)
    assert roofline.memory_time_s(320e9, 320.0) == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("clock_khz", "bus_bits", "expected"),
    [
        (5_001_000, 256, 320.064),  # T4, GDDR6
        (2_619_000, 5120, 3352.32),  # H100 SXM, HBM3
        (1_215_000, 5120, 1555.2),  # A100 40GB, HBM2
        (6_251_000, 192, 300.048),  # L4, GDDR6
    ],
)
def test_peak_bandwidth_from_attributes(clock_khz: int, bus_bits: int, expected: float) -> None:
    assert roofline.peak_bandwidth_gbs(clock_khz, bus_bits) == pytest.approx(expected)


def test_fp32_peak() -> None:
    # T4: 40 SMs x 64 lanes x 1.59 GHz x 2
    assert roofline.fp32_peak_tflops(40, 64, 1_590_000) == pytest.approx(8.1408)
    # H100 SXM: 132 SMs x 128 lanes x 1.98 GHz x 2
    assert roofline.fp32_peak_tflops(132, 128, 1_980_000) == pytest.approx(66.9, rel=1e-3)
    assert roofline.fp32_lanes_per_sm(7, 5) == 64
    assert roofline.fp32_lanes_per_sm(9, 0) == 128
    assert roofline.fp32_lanes_per_sm(1, 0) is None


def test_fused_instruction_count() -> None:
    assert roofline.fused_fp32_instructions(1, 8, 8) == 64 * (1 + 1.125)
    assert roofline.fused_fp32_instructions(8, 8, 8) == 64 * (1 + 9)


def test_predicted_crossover() -> None:
    ips_t4 = roofline.fp32_instructions_per_s(40, 64, 1_590_000)
    m_t4 = roofline.predicted_crossover_batch(4096, 4096, 128, 320.064, ips_t4)
    ips_h100 = roofline.fp32_instructions_per_s(132, 128, 1_980_000)
    m_h100 = roofline.predicted_crossover_batch(4096, 4096, 128, 3352.32, ips_h100)
    # (0.516 bytes per weight x instructions per byte - 1) / 1.125: about 4.9 on a T4, 3.7 on an H100
    assert m_t4 == 5
    assert m_h100 == 4
    # below the crossover the memory time is longer, at it the instruction time is
    for m, ok in ((m_t4 - 1, False), (m_t4, True)):
        t_mem = roofline.memory_time_s(roofline.min_bytes("int4", 4096, 4096, m, 128), 320.064)
        assert (roofline.fused_alu_time_s(m, 4096, 4096, ips_t4) > t_mem) is ok
    assert roofline.predicted_crossover_batch(4096, 4096, 128, 1e-3, 1e30, max_m=8) is None


def test_weight_copies() -> None:
    l2 = 50 * 2**20
    w = roofline.weight_bytes("int4", 4096, 4096, 128)
    c = roofline.weight_copies(w, l2)
    assert c * w >= 3 * l2
    assert (c - 1) * w < 3 * l2
    assert roofline.weight_copies(10 * l2, l2) == 1
    assert roofline.weight_copies(1, l2, max_copies=64) == 64
    with pytest.raises(ValueError):
        roofline.weight_copies(0, l2)


def test_measured_crossover() -> None:
    assert roofline.measured_crossover_batch({1: 10.0, 2: 10.5, 4: 11.9, 8: 12.1, 16: 20.0}) == 8
    assert roofline.measured_crossover_batch({1: 10.0, 2: 10.0}) is None
    assert roofline.measured_crossover_batch({2: 10.0}) is None


def test_datasheet_matching() -> None:
    t4 = gpus.datasheet("Tesla T4")
    h100 = gpus.datasheet("NVIDIA H100 80GB HBM3")
    h100_pcie = gpus.datasheet("NVIDIA H100 PCIe")
    l40s = gpus.datasheet("NVIDIA L40S")
    l4 = gpus.datasheet("NVIDIA L4")
    a100 = gpus.datasheet("NVIDIA A100-SXM4-40GB")
    assert t4 is not None and t4["bandwidth_gbs"] == 320.0
    assert h100 is not None and h100["match"] == "H100"
    assert h100_pcie is not None and h100_pcie["match"] == "H100 PCIe"
    assert l40s is not None and l40s["match"] == "L40S"
    assert l4 is not None and l4["match"] == "L4"
    assert a100 is not None and a100["bandwidth_gbs"] == 1555.0
    assert gpus.datasheet("Some GPU") is None
