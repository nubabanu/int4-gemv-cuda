# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Compile the extension without a GPU, the way load_inline would, and report registers and spills.

The C++ part (declarations and the generated Python bindings) goes through the host compiler, the
CUDA part through nvcc once per architecture, with ptxas printing registers and spills per kernel.
Nothing is linked or run. CI runs this in an nvidia/cuda devel container with the CPU build of
torch, whose headers include the CUDA parts.

python scripts/compile_check.py --arch 75 80 90 --max-spill-bytes 16
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.utils import cpp_extension

from w4.ops import CUDA_FLAGS, extension_sources


def module_def(functions: list[str]) -> str:
    lines = ["PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {"]
    lines += [f'm.def("{f}", torch::wrap_pybind_function({f}), "{f}");' for f in functions]
    lines.append("}")
    return "\n".join(lines) + "\n"


def run(cmd: list[str]) -> str:
    print("$", " ".join(cmd[:3]), "...", cmd[-1] if not cmd[-1].startswith("-") else "", flush=True)
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    output = proc.stdout + proc.stderr
    if proc.returncode != 0:
        print(output)
        raise SystemExit(f"compile failed: exit code {proc.returncode}")
    return output


def demangle(names: list[str]) -> dict[str, str]:
    tool = shutil.which("c++filt")
    if not tool or not names:
        return {n: n for n in names}
    out = subprocess.run(
        [tool], check=False, input="\n".join(names), capture_output=True, text=True
    ).stdout.splitlines()
    return dict(zip(names, out, strict=False))


def parse_ptxas(text: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for line in text.splitlines():
        m = re.search(r"Compiling entry function '(\S+)' for '(sm_\d+a?)'", line)
        if m:
            current = {"mangled": m.group(1), "arch": m.group(2)}
            rows.append(current)
            continue
        if current is None:
            continue
        m = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", line)
        if m:
            current["stack"], current["spill_stores"], current["spill_loads"] = map(int, m.groups())
        m = re.search(r"Used (\d+) registers", line)
        if m:
            current["registers"] = int(m.group(1))
    return [r for r in rows if r["mangled"].startswith("_ZN2w4")]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", nargs="+", default=["75", "80", "90"])
    ap.add_argument(
        "--max-spill-bytes", type=int, default=None, help="fail if a kernel spills more than this many bytes"
    )
    ap.add_argument("--cuda-home", default=os.environ.get("CUDA_HOME", "/usr/local/cuda"))
    args = ap.parse_args(argv)

    cpp, cuda, functions = extension_sources()
    tmp = Path(tempfile.mkdtemp(prefix="w4-compile-"))
    main_cpp = tmp / "main.cpp"
    main_cpp.write_text("#include <torch/extension.h>\n" + cpp + "\n" + module_def(functions), encoding="utf-8")
    cuda_cu = tmp / "cuda.cu"
    cuda_cu.write_text(
        "#include <torch/types.h>\n#include <cuda.h>\n#include <cuda_runtime.h>\n" + cuda, encoding="utf-8"
    )

    includes = [*cpp_extension.include_paths("cpu"), os.path.join(args.cuda_home, "include")]
    includes.append(sysconfig.get_paths()["include"])
    inc = [f"-I{p}" for p in includes]
    defs = [
        "-DTORCH_EXTENSION_NAME=w4ext",
        "-DTORCH_API_INCLUDE_EXTENSION_H",
        f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}",
        # The CPU build of torch lacks one header that CUDA builds generate (it only sets an
        # export macro); torch's headers offer this switch to do without it.
        "-DC10_CUDA_NO_CMAKE_CONFIGURE_FILE",
    ]

    cxx = os.environ.get("CXX", "c++")
    run([cxx, "-std=c++20", "-fPIC", "-O1", "-Wall", *inc, *defs, "-c", "-o", str(tmp / "main.o"), str(main_cpp)])
    print("host part (declarations and bindings): ok")

    nvcc = os.path.join(args.cuda_home, "bin", "nvcc")
    print(run([nvcc, "--version"]).strip().splitlines()[-1])
    kernels = []
    for arch in args.arch:
        out = run(
            [
                nvcc,
                "-std=c++20",
                *cpp_extension.COMMON_NVCC_FLAGS,
                *CUDA_FLAGS,
                f"-gencode=arch=compute_{arch},code=sm_{arch}",
                "-Xptxas=-v",
                "--compiler-options",
                "-fPIC",
                *inc,
                *defs,
                "-c",
                "-o",
                str(tmp / f"cuda_{arch}.o"),
                str(cuda_cu),
            ]
        )
        kernels += parse_ptxas(out)
        print(f"sm_{arch}: ok")

    names = demangle(sorted({k["mangled"] for k in kernels}))
    print(f"\n{'kernel':<40} {'arch':<7} {'regs':>5} {'stack':>6} {'spill st':>9} {'spill ld':>9}", flush=True)
    for k in kernels:
        short = names[k["mangled"]].split("(")[0]
        counts = [k.get(key, -1) for key in ("registers", "stack", "spill_stores", "spill_loads")]
        print(f"{short:<40} {k['arch']:<7} {counts[0]:>5} {counts[1]:>6} {counts[2]:>9} {counts[3]:>9}", flush=True)
    if not kernels:
        raise SystemExit("ptxas reported no w4 kernels")
    spills = [k for k in kernels if k.get("spill_stores", 0) or k.get("spill_loads", 0)]
    print(f"{len(spills)} of {len(kernels)} kernel builds spill registers")
    too_many = [k for k in spills if args.max_spill_bytes is not None and k["spill_stores"] > args.max_spill_bytes]
    if too_many:
        raise SystemExit(f"{len(too_many)} kernel builds spill more than {args.max_spill_bytes} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
