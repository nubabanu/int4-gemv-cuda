# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Markdown tables from a results.json.

python -m w4.report results/t4/results.json                      print the tables
python -m w4.report results/t4/results.json --readme README.md   write them into README.md between
                                                                 <!-- results:TAG:start --> and <!-- results:TAG:end -->
python -m w4.report results/t4/results.json --readme README.md --check   fail if README.md is out of date
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from w4 import roofline
from w4.schema import assert_valid

KERNEL_LABELS = {
    "w4_fused": "4-bit fused (this repo)",
    "w4_naive": "4-bit naive: dequantize, then cuBLAS",
    "fp16_cublas": "fp16 cuBLAS (torch.mm)",
    "w4_torch_tinygemm": "4-bit torch tinygemm (bf16)",
}
KERNEL_ORDER = ["w4_fused", "w4_torch_tinygemm", "w4_naive", "fp16_cublas"]


def _shape(n: int, k: int) -> str:
    return f"{n} x {k}"


def _perf(results: dict[str, Any], kernel: str) -> dict[tuple[int, int, int], dict[str, Any]]:
    return {(r["n"], r["k"], r["m"]): r for r in results["performance"] if r["kernel"] == kernel}


def _shapes(results: dict[str, Any]) -> list[tuple[int, int]]:
    seen: list[tuple[int, int]] = []
    for r in results["performance"]:
        if (r["n"], r["k"]) not in seen:
            seen.append((r["n"], r["k"]))
    return seen


def _batches(results: dict[str, Any]) -> list[int]:
    return sorted({r["m"] for r in results["performance"]})


def gpu_line(results: dict[str, Any]) -> str:
    g = results["gpu"]
    parts = [
        f"GPU: {g['name']}",
        f"peak DRAM bandwidth {g['peak_bandwidth_gbs']:.0f} GB/s ({g['peak_bandwidth_source']})",
    ]
    rb = results.get("read_bandwidth")
    if rb:
        parts.append(
            f"a plain read kernel reached {rb['gbs_median']:.0f} GB/s ({rb['pct_peak_bandwidth']:.1f}% of peak)"
        )
    sw = results["software"]
    parts.append(f"torch {sw.get('torch')}, CUDA {sw.get('cuda')}")
    return ", ".join(parts) + "."


def batch1_table(results: dict[str, Any]) -> str:
    rows = [
        "| Layer (N x K) | Kernel | Time, median (p10 to p90) | Achieved bandwidth | Share of peak "
        "| Speedup over fp16 |",
        "|---|---|---|---|---|---|",
    ]
    for n, k in _shapes(results):
        for kernel in KERNEL_ORDER:
            r = _perf(results, kernel).get((n, k, 1))
            if r is None:
                continue
            speed = "baseline" if kernel == "fp16_cublas" else f"{r['speedup_vs_fp16']:.2f}x"
            rows.append(
                f"| {_shape(n, k)} | {KERNEL_LABELS.get(kernel, kernel)} | {r['time_us_median']:.1f} us "
                f"({r['time_us_p10']:.1f} to {r['time_us_p90']:.1f}) | {r['gbs']:.0f} GB/s | "
                f"{r['pct_peak_bandwidth']:.1f}% | {speed} |"
            )
    return "\n".join(rows)


def sweep_table(results: dict[str, Any], kernel: str = "w4_fused") -> str:
    shapes = _shapes(results)
    perf = _perf(results, kernel)
    head = "| Batch | " + " | ".join(_shape(n, k) for n, k in shapes) + " |"
    rows = [head, "|---|" + "---|" * len(shapes)]
    for m in _batches(results):
        cells = []
        for n, k in shapes:
            r = perf.get((n, k, m))
            if r is None:
                cells.append("")
                continue
            speed = f", {r['speedup_vs_fp16']:.2f}x fp16" if r["speedup_vs_fp16"] is not None else ""
            cells.append(f"{r['time_us_median']:.1f} us, {r['pct_peak_bandwidth']:.0f}%{speed}")
        rows.append(f"| {m} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def crossover_table(results: dict[str, Any]) -> str:
    g = results["gpu"]
    gs = results["config"]["group_size"]
    perf = _perf(results, "w4_fused")
    rows = [
        "| Layer (N x K) | Batch where time passes 1.2x batch 1 (measured) "
        "| Same, predicted from the FP32 instruction count |",
        "|---|---|---|",
    ]
    for n, k in _shapes(results):
        times = {m: r["time_us_median"] for (nn, kk, m), r in perf.items() if (nn, kk) == (n, k)}
        measured = roofline.measured_crossover_batch(times)
        predicted = None
        if g.get("fp32_lanes_per_sm") and g.get("sm_count") and g.get("clock_khz"):
            ips = roofline.fp32_instructions_per_s(g["sm_count"], g["fp32_lanes_per_sm"], g["clock_khz"])
            predicted = roofline.predicted_crossover_batch(n, k, gs, g["peak_bandwidth_gbs"], ips)
        top = max(times) if times else None
        m_text = str(measured) if measured is not None else f"not reached up to {top}"
        p_text = str(predicted) if predicted is not None else "unknown"
        rows.append(f"| {_shape(n, k)} | {m_text} | {p_text} |")
    return "\n".join(rows)


def correctness_table(results: dict[str, Any]) -> str:
    rows = [
        "| Kernel | Reference | Cases | Passed | Worst relative error | Worst max error / max output |",
        "|---|---|---|---|---|---|",
    ]
    by_kernel: dict[str, list[dict[str, Any]]] = {}
    for r in results["correctness"]:
        by_kernel.setdefault(r["kernel"], []).append(r)
    for kernel in KERNEL_ORDER:
        recs = by_kernel.get(kernel)
        if not recs:
            continue
        passed = sum(r["passed"] for r in recs)
        rows.append(
            f"| {KERNEL_LABELS.get(kernel, kernel)} | {recs[0]['reference']} | {len(recs)} | {passed} | "
            f"{max(r['rel_fro_err'] for r in recs):.2e} | {max(r['max_abs_err_normalized'] for r in recs):.2e} |"
        )
    return "\n".join(rows)


def quantization_table(results: dict[str, Any]) -> str:
    rows = [
        "| Layer (N x K) | Weight error, relative | Output error, relative | Same q and scales as NumPy |",
        "|---|---|---|---|",
    ]
    for r in results["quantization"]:
        same = {True: "yes", False: "NO", None: "not checked"}[r["matches_numpy"]]
        rows.append(
            f"| {_shape(r['n'], r['k'])} | {r['weight_rel_fro_err']:.4f} | {r['output_rel_fro_err']:.4f} | {same} |"
        )
    return "\n".join(rows)


def skipped_lines(results: dict[str, Any]) -> str:
    return "\n".join(f"- {s['kernel']} was skipped: {s['reason']}" for s in results["skipped"])


def render(results: dict[str, Any], source: str = "") -> str:
    parts = []
    if results["dry_run"]:
        parts.append("**DRY RUN ON A CPU. These numbers say nothing about any GPU.**")
    parts.append(gpu_line(results) + (f" File: `{source}`." if source else ""))
    parts += ["Batch 1 (one token, the decode case):", batch1_table(results)]
    parts += ["Fused kernel over the batch (time, share of peak bandwidth, speedup over fp16):", sweep_table(results)]
    parts += ["Where the fused kernel stops being bandwidth bound:", crossover_table(results)]
    parts += ["Correctness against a float64 reference:", correctness_table(results)]
    parts += ["Error of the 4-bit format itself, against the float16 weights:", quantization_table(results)]
    skipped = skipped_lines(results)
    if skipped:
        parts.append(skipped)
    return "\n\n".join(parts) + "\n"


def replace_block(text: str, tag: str, block: str) -> str:
    start = f"<!-- results:{tag}:start -->"
    end = f"<!-- results:{tag}:end -->"
    i = text.find(start)
    j = text.find(end)
    if i < 0 or j < i:
        raise ValueError(f"markers for {tag!r} not found")
    return text[: i + len(start)] + "\n\n" + block + "\n" + text[j:]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results")
    ap.add_argument("--readme")
    ap.add_argument("--tag", default="gpu")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--allow-dry-run", action="store_true")
    args = ap.parse_args(argv)
    results = json.loads(Path(args.results).read_text(encoding="utf-8"))
    assert_valid(results)
    if results["dry_run"] and args.readme and not args.allow_dry_run:
        print("refusing to put dry-run numbers into a README", file=sys.stderr)
        return 2
    block = render(results, Path(args.results).as_posix())
    if not args.readme:
        print(block)
        return 0
    readme = Path(args.readme)
    old = readme.read_text(encoding="utf-8")
    new = replace_block(old, args.tag, block)
    if args.check:
        if new != old:
            print(f"{readme} is out of date for {args.results}", file=sys.stderr)
            return 1
        return 0
    readme.write_text(new, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
