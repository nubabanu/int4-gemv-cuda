# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Time the OpenCL 4-bit GEMV on the AMD Radeon RX 6950 XT.

python -m opencl.bench --out results/rx6950xt-opencl

Selects the device by board name. Checks a small shape against NumPy before
timing, then times batch 1 of 8192 x 8192 with OpenCL event profiling after a
warmup. Exits without writing a result if the device is missing, the kernel
does not build, or the NumPy check fails.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from opencl.gemv import (
    BOARD_NAME,
    BUILD_OPTIONS,
    TOL_MAX_NORM,
    TOL_REL_FRO,
    Session,
    compare_small,
    device_facts,
    find_rx6950xt,
    list_devices,
)
from w4 import quant, roofline

N = 8192
K = 8192
M = 1
GROUP = 128
WARMUP = 20
REPS = 50
# AMD product page for this board, not a number measured on this machine.
PRODUCT_PAGE = "https://www.amd.com/en/products/graphics/desktops/radeon/6000-series/amd-radeon-rx-6950-xt.html"
PRODUCT_DRAM_GBS = 576.0
PRODUCT_INFINITY_CACHE_BYTES = 128 * 1024 * 1024


def _problem(seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    weights = (rng.standard_normal((N, K), dtype=np.float32) * np.float32(0.02)).astype(np.float16)
    x = rng.standard_normal((M, K), dtype=np.float32).astype(np.float16)
    q, scales = quant.quantize(weights, GROUP)
    return x, quant.pack(q), scales


def _check_large(session: Session, kind: str, x: np.ndarray, packed: np.ndarray, scales: np.ndarray) -> dict[str, Any]:
    y = session.run(kind, x, packed, scales, GROUP)
    if not np.isfinite(y.astype(np.float64)).all():
        raise AssertionError(f"large-shape {kind} produced a non-finite value")
    ref = quant.reference_gemv(x, packed, scales, GROUP)
    stats = quant.error_stats(y.astype(np.float64), ref)
    if stats["rel_fro_err"] > TOL_REL_FRO or stats["max_abs_err_normalized"] > TOL_MAX_NORM:
        raise AssertionError(f"large-shape {kind} disagreed with NumPy: {stats}")
    return {"kernel": kind, "passed": True, "m": M, "n": N, "k": K, "group_size": GROUP, **stats}


def _summary(samples_us: np.ndarray, nbytes: int) -> dict[str, Any]:
    median_us = float(np.median(samples_us))
    seconds = median_us / 1e6
    achieved = roofline.gbs(nbytes, seconds)
    return {
        "time_us_median": median_us,
        "time_us_p10": float(np.percentile(samples_us, 10)),
        "time_us_p90": float(np.percentile(samples_us, 90)),
        "time_us_min": float(np.min(samples_us)),
        "time_us_max": float(np.max(samples_us)),
        "reps": int(samples_us.size),
        "warmup_launches": WARMUP,
        "launches_per_rep": 1,
        "weight_copies": 1,
        "bytes_min": nbytes,
        "gbs": achieved,
        "time_us_samples": [float(value) for value in samples_us],
    }


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/rx6950xt-opencl"))
    args = parser.parse_args(argv)
    seen = list_devices()
    found = find_rx6950xt()
    if found is None:
        print("AMD Radeon RX 6950 XT was not found. Not writing a result.", file=sys.stderr)
        for item in seen:
            print(
                f"  index {item['index']}: board {item['board_name']!r} name {item['name']!r} "
                f"compute units {item['max_compute_units']}",
                file=sys.stderr,
            )
        return 1
    cl_platform, device = found
    facts = device_facts(cl_platform, device)
    if facts["board_name"] != BOARD_NAME or facts["name"] == "gfx1036":
        print(f"refusing device {facts}", file=sys.stderr)
        return 1
    print(
        f"selected board {facts['board_name']!r} name {facts['name']!r} "
        f"compute units {facts['max_compute_units']} driver {facts['driver_version']}",
        flush=True,
    )
    session = Session(cl_platform, device)
    print("checking small shapes against NumPy", flush=True)
    small = compare_small(session)
    print("small-shape check passed", flush=True)
    print("generating 8192x8192 weights", flush=True)
    x, packed, scales = _problem()
    nbytes = roofline.min_bytes("int4", N, K, M, GROUP)
    print(f"timing fused, byte count {nbytes}", flush=True)
    fused = _summary(session.time_us("fused", x, packed, scales, GROUP, WARMUP, REPS), nbytes)
    print(f"fused median {fused['time_us_median']:.3f} us, {fused['gbs']:.6f} GB/s", flush=True)
    print("timing naive", flush=True)
    naive = _summary(session.time_us("naive", x, packed, scales, GROUP, WARMUP, REPS), nbytes)
    print(f"naive median {naive['time_us_median']:.3f} us, {naive['gbs']:.6f} GB/s", flush=True)
    print("checking the 8192x8192 outputs against NumPy", flush=True)
    large = {
        "fused": _check_large(session, "fused", x, packed, scales),
        "naive": _check_large(session, "naive", x, packed, scales),
    }
    note = (
        "OpenCL event profiling after warmup on one weight buffer. "
        "Achieved GB/s is w4.roofline.min_bytes (packed weights and scales once, plus float16 x and y) "
        "divided by the median profiled kernel time. "
        f"AMD's product page lists up to {PRODUCT_DRAM_GBS:.0f} GB/s GDDR6 and "
        f"{PRODUCT_INFINITY_CACHE_BYTES // (1024 * 1024)} MB Infinity Cache for this board; "
        "those figures were not measured here. The working set fits in that cache, and this run does not "
        "cycle cold weight copies. This is not a CUDA run and it does not replace the Blackwell, T4, "
        "or RTX 3050 tables."
    )
    payload: dict[str, Any] = {
        "schema": "opencl-rx6950xt-gemv-1",
        "runtime": "opencl",
        "cuda": False,
        "replaces_blackwell_t4_or_rtx3050_tables": False,
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "device": facts,
        "devices_seen": seen,
        "selection": "OpenCL board name exactly 'AMD Radeon RX 6950 XT', not device index",
        "amd_product_page": {
            "url": PRODUCT_PAGE,
            "memory_bandwidth_gbs": PRODUCT_DRAM_GBS,
            "infinity_cache_bytes": PRODUCT_INFINITY_CACHE_BYTES,
            "note": "Published AMD specification. Not a measurement from this run.",
        },
        "arithmetic": {
            "group_size": GROUP,
            "packing": "eight 4-bit values per 32-bit word; column 8*j+i in bits 4*i..4*i+3",
            "dequant": "(q - 8) * scale",
            "accumulate": "float32",
            "output": "float16",
            "build_options": BUILD_OPTIONS,
        },
        "shape": {"m": M, "n": N, "k": K, "group_size": GROUP},
        "byte_count": {
            "formula": "w4.roofline.min_bytes('int4', n, k, m, group_size)",
            "description": "packed weights once, float16 scales once, plus float16 x and y",
            "bytes": nbytes,
        },
        "timing": {
            "method": "opencl event profiling (device command start to end) after warmup",
            "warmup_launches": WARMUP,
            "reps": REPS,
            "weight_copies": 1,
            "note": note,
        },
        "kernels": {"fused": fused, "naive": naive},
        "small_shape_check": small,
        "large_shape_check": large,
        "software": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pyopencl": importlib.metadata.version("pyopencl"),
            "driver": facts["driver_version"],
        },
    }
    if facts["name"] == "gfx1030" and facts["max_compute_units"] == 40:
        payload["device"]["compute_units_note"] = (
            "clinfo and OpenCL report 40 compute units for gfx1030. AMD's product page lists "
            "80 compute units; RDNA OpenCL reports workgroup processors. The device was selected "
            "by board name."
        )
    out = args.out / "results.json"
    _write(out, payload)
    print(f"wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
