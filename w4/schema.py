# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""The layout of results.json, and a check that a file follows it."""

from typing import Any

SCHEMA_VERSION = 1

NUM = (int, float)
OPT_NUM = (int, float, type(None))
OPT_STR = (str, type(None))

TOP = {
    "schema_version": int,
    "created_utc": str,
    "dry_run": bool,
    "gpu": dict,
    "software": dict,
    "config": dict,
    "read_bandwidth": (dict, type(None)),
    "kernel_resources": list,
    "quantization": list,
    "correctness": list,
    "performance": list,
    "skipped": list,
}

GPU = {
    "name": str,
    "compute_capability": OPT_STR,
    "sm_count": OPT_NUM,
    "clock_khz": OPT_NUM,
    "memory_clock_khz": OPT_NUM,
    "bus_width_bits": OPT_NUM,
    "l2_bytes": int,
    "peak_bandwidth_gbs": NUM,
    "peak_bandwidth_source": str,
    "datasheet_bandwidth_gbs": OPT_NUM,
    "fp32_lanes_per_sm": OPT_NUM,
    "fp32_peak_tflops": OPT_NUM,
    "fp16_tensor_peak_tflops": OPT_NUM,
}

QUANTIZATION = {
    "n": int,
    "k": int,
    "group_size": int,
    "weight_rel_fro_err": NUM,
    "weight_max_abs_err": NUM,
    "weight_max_abs": NUM,
    "output_m": int,
    "output_rel_fro_err": NUM,
    "matches_numpy": (bool, type(None)),
}

CORRECTNESS = {
    "kernel": str,
    "n": int,
    "k": int,
    "m": int,
    "reference": str,
    "max_abs_err": NUM,
    "max_abs_ref": NUM,
    "max_abs_err_normalized": NUM,
    "rel_fro_err": NUM,
    "tol_rel_fro": NUM,
    "tol_max_normalized": NUM,
    "passed": bool,
}

PERFORMANCE = {
    "kernel": str,
    "weight_format": str,
    "n": int,
    "k": int,
    "m": int,
    "group_size": int,
    "time_us_median": NUM,
    "time_us_p10": NUM,
    "time_us_p90": NUM,
    "time_us_min": NUM,
    "time_us_max": NUM,
    "reps": int,
    "launches_per_rep": int,
    "weight_copies": int,
    "timing_mode": str,
    "bytes_min": int,
    "gbs": NUM,
    "pct_peak_bandwidth": NUM,
    "pct_measured_read_bandwidth": OPT_NUM,
    "flops": int,
    "tflops": NUM,
    "arithmetic_intensity": NUM,
    "bandwidth_limit_us": NUM,
    "speedup_vs_fp16": OPT_NUM,
}

SKIPPED = {"kernel": str, "reason": str}


def _check(obj: Any, spec: dict[str, Any], where: str, errors: list[str]) -> None:
    if not isinstance(obj, dict):
        errors.append(f"{where}: expected an object")
        return
    for key, types in spec.items():
        if key not in obj:
            errors.append(f"{where}: missing {key!r}")
        elif isinstance(obj[key], bool) and bool not in (types if isinstance(types, tuple) else (types,)):
            errors.append(f"{where}.{key}: bool where a number is expected")
        elif not isinstance(obj[key], types):
            errors.append(f"{where}.{key}: {type(obj[key]).__name__} is not {types}")


def validate(results: dict[str, Any]) -> list[str]:
    """All problems found; an empty list means the file is valid."""
    errors: list[str] = []
    _check(results, TOP, "results", errors)
    if errors:
        return errors
    if results["schema_version"] != SCHEMA_VERSION:
        errors.append(f"results.schema_version: expected {SCHEMA_VERSION}")
    _check(results["gpu"], GPU, "gpu", errors)
    for name, spec in (
        ("quantization", QUANTIZATION),
        ("correctness", CORRECTNESS),
        ("performance", PERFORMANCE),
        ("skipped", SKIPPED),
    ):
        for i, rec in enumerate(results[name]):
            _check(rec, spec, f"{name}[{i}]", errors)
    if not results["dry_run"] and not results["performance"]:
        errors.append("results.performance: empty")
    return errors


def assert_valid(results: dict[str, Any]) -> None:
    errors = validate(results)
    if errors:
        raise ValueError("results do not follow the schema:\n" + "\n".join(errors[:20]))
