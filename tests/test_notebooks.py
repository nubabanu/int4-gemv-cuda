# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import make_notebooks  # noqa: E402


def test_notebooks_are_up_to_date() -> None:
    assert make_notebooks.main(["--check"]) == 0


def test_standalone_notebook_carries_every_runtime_file() -> None:
    runtime = {
        p.relative_to(ROOT).as_posix() for p in (ROOT / "w4").rglob("*") if p.suffix in {".py", ".cu", ".cuh", ".cpp"}
    }
    runtime.add("run_bench.py")
    assert runtime == set(make_notebooks.FILES)


def test_standalone_cells_write_the_files_verbatim() -> None:
    nb = json.loads((ROOT / "colab_standalone.ipynb").read_text(encoding="utf-8"))
    written = {}
    for cell in nb["cells"]:
        src = "".join(cell["source"])
        if src.startswith("%%writefile "):
            first, _, body = src.partition("\n")
            written[first.split(" ", 1)[1]] = body
    assert set(written) == set(make_notebooks.FILES)
    for rel, body in written.items():
        assert body == (ROOT / rel).read_text(encoding="utf-8"), rel


def test_clone_notebook_runs_the_runner() -> None:
    nb = json.loads((ROOT / "colab.ipynb").read_text(encoding="utf-8"))
    sources = ["".join(c["source"]) for c in nb["cells"]]
    assert any("git clone" in s for s in sources)
    assert any("python run_bench.py --out" in s for s in sources)
    assert nb["metadata"]["accelerator"] == "GPU"
