# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Zuhal Karadavut

"""The OpenCL kernels match the NumPy reference on a small shape.

Skipped when pyopencl is missing or the RX 6950 XT is not the selected device.
The one-compute-unit iGPU is not used: selection is the board name.
"""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np
import pytest

from w4 import quant


def test_small_shape_opencl_matches_numpy() -> None:
    pytest.importorskip("pyopencl")
    gemv: Any = importlib.import_module("opencl.gemv")
    found = gemv.find_rx6950xt()
    if found is None:
        pytest.skip("AMD Radeon RX 6950 XT is not available")
    platform, device = found
    if gemv.board_name(device) != "AMD Radeon RX 6950 XT" or device.name == "gfx1036":
        pytest.fail("device selection did not return the RX 6950 XT")
    session = gemv.Session(platform, device)

    x = np.ones((1, 128), dtype=np.float16)
    packed = quant.pack(np.full((1, 128), 15, dtype=np.uint8))
    scales = np.ones((1, 1), dtype=np.float16)
    ref = quant.reference_gemv(x, packed, scales, 128)
    for kind in ("fused", "naive"):
        y = session.run(kind, x, packed, scales, 128)
        np.testing.assert_array_equal(y, np.full((1, 1), np.float16(896)))
        stats = quant.error_stats(y.astype(np.float64), ref)
        assert stats["max_abs_err"] == 0.0
        assert stats["rel_fro_err"] == 0.0

    report = gemv.compare_small(session)
    assert report["passed"] is True
    random_cases = [case for case in report["cases"] if str(case["label"]).startswith("random")]
    exact_cases = [case for case in report["cases"] if str(case["label"]).startswith("exact")]
    assert {case["kernel"] for case in random_cases} == {"fused", "naive"}
    assert exact_cases
    for case in random_cases:
        assert case["rel_fro_err"] <= gemv.TOL_REL_FRO
        assert case["max_abs_err_normalized"] <= gemv.TOL_MAX_NORM
    for case in exact_cases:
        assert case["exact_match"] is True
        assert case["max_abs_err"] == 0.0
