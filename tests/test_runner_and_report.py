# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Zuhal Karadavut

import copy
import json
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

import run_bench  # noqa: E402
from w4 import report, schema  # noqa: E402


@pytest.fixture(scope="module")
def dry_results(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    out = tmp_path_factory.mktemp("dry")
    code = run_bench.main(["--dry-run", "--out", str(out), "--shapes", "64x256,32x128", "--batches", "1,2,4"])
    assert code == 0
    return dict(json.loads((out / "results.json").read_text(encoding="utf-8")))


def test_dry_run_writes_a_valid_file(dry_results: dict[str, Any]) -> None:
    assert schema.validate(dry_results) == []
    assert dry_results["dry_run"] is True


def test_dry_run_covers_every_kernel_and_batch(dry_results: dict[str, Any]) -> None:
    kernels = {r["kernel"] for r in dry_results["performance"]}
    assert kernels == {"w4_fused", "w4_naive", "fp16_cublas", "w4_torch_tinygemm"}
    assert {r["m"] for r in dry_results["performance"]} == {1, 2, 4}
    # correctness also for a batch that is not a template size and one above 32, and the edge shapes
    fused = {(r["n"], r["k"], r["m"]) for r in dry_results["correctness"] if r["kernel"] == "w4_fused"}
    assert (64, 256, 3) in fused and (64, 256, 40) in fused
    assert (1001, 384, 3) in fused and (8, 128, 40) in fused
    assert all(r["passed"] for r in dry_results["correctness"])


def test_dry_run_numbers_are_consistent(dry_results: dict[str, Any]) -> None:
    peak = dry_results["gpu"]["peak_bandwidth_gbs"]
    for r in dry_results["performance"]:
        t = r["time_us_median"] / 1e6
        assert r["gbs"] == pytest.approx(r["bytes_min"] / t / 1e9)
        assert r["pct_peak_bandwidth"] == pytest.approx(100 * r["gbs"] / peak)
        assert r["tflops"] == pytest.approx(2 * r["m"] * r["n"] * r["k"] / t / 1e12)
        assert r["time_us_p10"] <= r["time_us_median"] <= r["time_us_p90"]
        if r["kernel"] == "fp16_cublas":
            assert r["speedup_vs_fp16"] == pytest.approx(1.0)
    q = dry_results["quantization"][0]
    assert q["matches_numpy"] is True
    assert 0.08 < q["weight_rel_fro_err"] < 0.16


def test_schema_catches_problems(dry_results: dict[str, Any]) -> None:
    bad = copy.deepcopy(dry_results)
    del bad["performance"][0]["gbs"]
    bad["correctness"][0]["passed"] = "yes"
    bad["gpu"]["l2_bytes"] = True
    errors = schema.validate(bad)
    assert any("missing 'gbs'" in e for e in errors)
    assert any("correctness[0].passed" in e for e in errors)
    assert any("gpu.l2_bytes" in e for e in errors)
    with pytest.raises(ValueError):
        schema.assert_valid(bad)
    assert schema.validate({"schema_version": 1}) != []


def test_report_renders_all_tables(dry_results: dict[str, Any]) -> None:
    text = report.render(dry_results)
    assert text.startswith("**DRY RUN")
    for heading in ("Batch 1", "over the batch", "stops being bandwidth bound", "Correctness", "4-bit format"):
        assert heading in text
    assert "| 64 x 256 | 4-bit fused (this repo) |" in text


def test_report_writes_and_checks_a_readme(dry_results: dict[str, Any], tmp_path: Path) -> None:
    res = tmp_path / "results.json"
    res.write_text(json.dumps(dry_results), encoding="utf-8")
    readme = tmp_path / "README.md"
    readme.write_text("before\n<!-- results:t4:start -->\nold\n<!-- results:t4:end -->\nafter\n", encoding="utf-8")
    # dry-run numbers never go into a README unless asked
    assert report.main([str(res), "--readme", str(readme), "--tag", "t4"]) == 2
    assert report.main([str(res), "--readme", str(readme), "--tag", "t4", "--allow-dry-run", "--check"]) == 1
    assert report.main([str(res), "--readme", str(readme), "--tag", "t4", "--allow-dry-run"]) == 0
    text = readme.read_text(encoding="utf-8")
    assert text.startswith("before\n") and text.endswith("after\n") and "old" not in text
    assert report.main([str(res), "--readme", str(readme), "--tag", "t4", "--allow-dry-run", "--check"]) == 0
    with pytest.raises(ValueError):
        report.replace_block("no markers", "t4", "x")


def test_parse_helpers() -> None:
    assert run_bench.parse_shapes("4096x11008,8x128") == [(4096, 11008), (8, 128)]
    assert run_bench.parse_ints("1,2,4,") == [1, 2, 4]
