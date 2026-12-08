# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Write colab.ipynb (clones the repository) and colab_standalone.ipynb (carries every source file
itself, so it runs without access to the repository). Both are generated from the files here.

python scripts/make_notebooks.py           write both
python scripts/make_notebooks.py --check   fail if a notebook is out of date
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
REPO_URL = "https://github.com/zuhalsicim/int4-gemv-cuda.git"
OUT = "results/colab"

# Everything run_bench.py needs at run time.
FILES = [
    "run_bench.py",
    "w4/__init__.py",
    "w4/quant.py",
    "w4/torch_quant.py",
    "w4/roofline.py",
    "w4/gpus.py",
    "w4/schema.py",
    "w4/bench.py",
    "w4/ops.py",
    "w4/report.py",
    "w4/csrc/kernels.cuh",
    "w4/csrc/binding.cu",
    "w4/csrc/binding.cpp",
]

INTRO = """# int4-gemv-cuda on a Colab GPU

Runs `run_bench.py`: a 4-bit weight GEMV kernel against fp16 cuBLAS on LLM layer shapes,
batch 1 to 32, with correctness checks against a float64 reference.

Pick a GPU first (Runtime, Change runtime type, T4 GPU). The CUDA build takes a minute or two,
the benchmark a few minutes. The last cell downloads `results.json`.
"""

STANDALONE_NOTE = """This version writes all source files itself, so it does not need to clone the repository.
`scripts/make_notebooks.py` generates it from the repository files.
"""


def _lines(text: str) -> list[str]:
    return text.splitlines(keepends=True)


def code(cell_id: str, text: str) -> dict[str, Any]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": cell_id,
        "metadata": {},
        "outputs": [],
        "source": _lines(text),
    }


def markdown(cell_id: str, text: str) -> dict[str, Any]:
    return {"cell_type": "markdown", "id": cell_id, "metadata": {}, "source": _lines(text)}


def notebook(cells: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


GPU_CELL = "!nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv\n"
RUN_CELL = f"!python run_bench.py --out {OUT}\n"
DOWNLOAD_CELL = f"""try:
    from google.colab import files

    files.download("{OUT}/results.json")
except ImportError:
    print("not on Colab; the file is {OUT}/results.json")
"""


def clone_notebook() -> dict[str, Any]:
    setup = f"!git clone --depth 1 {REPO_URL}\n%cd int4-gemv-cuda\n!pip -q install ninja\n"
    return notebook(
        [
            markdown("intro", INTRO),
            code("gpu", GPU_CELL),
            code("setup", setup),
            code("run", RUN_CELL),
            code("download", DOWNLOAD_CELL),
        ]
    )


def standalone_notebook() -> dict[str, Any]:
    setup = (
        'import os\n\nos.makedirs("int4-gemv-cuda/w4/csrc", exist_ok=True)\n%cd int4-gemv-cuda\n!pip -q install ninja\n'
    )
    cells = [markdown("intro", INTRO + "\n" + STANDALONE_NOTE), code("gpu", GPU_CELL), code("setup", setup)]
    for i, rel in enumerate(FILES):
        text = (ROOT / rel).read_text(encoding="utf-8")
        if not text.endswith("\n"):
            text += "\n"
        cells.append(code(f"file-{i:02d}", f"%%writefile {rel}\n{text}"))
    cells += [code("run", RUN_CELL), code("download", DOWNLOAD_CELL)]
    return notebook(cells)


def render(nb: dict[str, Any]) -> str:
    return json.dumps(nb, indent=1, ensure_ascii=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    stale = []
    for name, nb in (("colab.ipynb", clone_notebook()), ("colab_standalone.ipynb", standalone_notebook())):
        path = ROOT / name
        text = render(nb)
        if args.check:
            if not path.exists() or path.read_text(encoding="utf-8") != text:
                stale.append(name)
        else:
            path.write_text(text, encoding="utf-8", newline="\n")
    if stale:
        print("out of date, run python scripts/make_notebooks.py: " + ", ".join(stale), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
