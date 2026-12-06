"""Build the Kaggle bootstrap for milestone 1.

The repository is private, so Kaggle can't clone it. Instead a single notebook
cell carries the files it needs as one base64 tar.gz, plus the commit they
were taken from, and then runs scripts/kaggle_j1.py. The cell prints the
SHA-256 of the archive it decoded, so I can check that what reached Kaggle is
exactly what was built here. The build refuses to run when an embedded file
differs from HEAD (unless --allow-dirty, for trying things out).

Outputs:
  notebooks/kaggle_j1_bootstrap.py   the cell, as plain text (to paste or type)
  notebooks/kaggle_j1.ipynb          the same cell in a notebook (to import)

    python scripts/build_kaggle_notebook.py
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OUT_DIR = REPO / "notebooks"
WORKDIR = "/tmp/kws"

# Everything the Kaggle run needs, relative to the repository root.
EMBEDDED = [
    "pyproject.toml",
    "tools/kwsatt/__init__.py",
    "tools/kwsatt/audio.py",
    "tools/kwsatt/features.py",
    "tools/kwsatt/dataset.py",
    "tools/kwsatt/quant.py",
    "tools/kwsatt/train.py",
    "tools/kwsatt/models/__init__.py",
    "tools/kwsatt/models/dscnn.py",
    "scripts/prepare_data.py",
    "scripts/train_dscnn.py",
    "scripts/report_j1.py",
    "scripts/kaggle_j1.py",
    "tests/python/test_features.py",
    "tests/python/test_dataset.py",
    "tests/python/test_dscnn_quant.py",
    "splits/summary.json",
]


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=REPO, text=True).strip()


def pack(files: dict[str, bytes]) -> bytes:
    """Deterministic tar.gz: sorted names, fixed mtime and owner."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz", compresslevel=9) as tar:
        for name in sorted(files):
            info = tarfile.TarInfo(name)
            info.size = len(files[name])
            info.mtime = 0
            info.mode = 0o644
            tar.addfile(info, io.BytesIO(files[name]))
    return buf.getvalue()


def unpack(archive: bytes) -> dict[str, bytes]:
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        return {m.name: tar.extractfile(m).read() for m in tar.getmembers() if m.isfile()}


def bootstrap_cell(archive: bytes, commit: str) -> str:
    """One line for the blob (no brackets or quotes inside it, so an editor
    that auto-closes them can't damage it), then the unpack-and-run code."""
    b64 = base64.b64encode(archive).decode("ascii")
    return (
        f'B = "{b64}"\n'
        f"import base64, hashlib, io, os, runpy, sys, tarfile\n"
        f"d = base64.b64decode(B)\n"
        f'print("archive sha256", hashlib.sha256(d).hexdigest(), len(d), "bytes")\n'
        f'tarfile.open(fileobj=io.BytesIO(d), mode="r:gz").extractall("{WORKDIR}", filter="data")\n'
        f'os.environ["KWSATT_GIT_COMMIT"] = "{commit}"\n'
        f'sys.argv = ["kaggle_j1.py"]\n'
        f'runpy.run_path("{WORKDIR}/scripts/kaggle_j1.py", run_name="__main__")\n'
    )


def notebook(cell: str, commit: str) -> dict:
    intro = (
        "# kws-attention-256k: milestone 1 on Kaggle\n\n"
        f"DS-CNN baseline, float then int8 QAT, seeds 0-2. The cell below carries the code of the private "
        f"repository at commit `{commit}` and runs `scripts/kaggle_j1.py`.\n\n"
        "Settings needed: **Accelerator = GPU**, **Internet = on**. Output: `/kaggle/working/results_j1.zip`."
    )
    return {"cells": [{"cell_type": "markdown", "metadata": {}, "source": intro.splitlines(keepends=True)},
                      {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                       "source": cell.splitlines(keepends=True)}],
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()

    dirty = git("status", "--porcelain", "--", *EMBEDDED)
    if dirty and not args.allow_dirty:
        print("embedded files differ from HEAD, commit first:\n" + dirty, file=sys.stderr)
        return 1
    commit = git("rev-parse", "--short", "HEAD") + ("-dirty" if dirty else "")
    # Read as text and re-encode, so Windows CRLF working copies give LF files.
    files = {rel: (REPO / rel).read_text(encoding="utf-8").encode("utf-8") for rel in EMBEDDED}
    archive = pack(files)
    cell = bootstrap_cell(archive, commit)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "kaggle_j1_bootstrap.py").write_bytes(cell.encode("ascii"))
    (args.out_dir / "kaggle_j1.ipynb").write_bytes(
        (json.dumps(notebook(cell, commit), indent=1) + "\n").encode("utf-8"))
    print(f"commit {commit}, {len(files)} files, archive {len(archive)} bytes, "
          f"sha256 {hashlib.sha256(archive).hexdigest()}, cell {len(cell)} characters")
    return 0


if __name__ == "__main__":
    sys.exit(main())
