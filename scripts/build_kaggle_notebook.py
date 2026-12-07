"""Build the Kaggle bootstrap of a milestone (kaggle_j1.py, kaggle_j2.py...).

The repository is private, so Kaggle can't clone it. Instead a single notebook
cell carries the files it needs as one base64 tar.gz, plus the commit they
were taken from, and then runs scripts/kaggle_<milestone>.py. The cell prints the
SHA-256 of the archive it decoded, so I can check that what reached Kaggle is
exactly what was built here. The build refuses to run when an embedded file
differs from HEAD (unless --allow-dirty, for trying things out).

Outputs:
  notebooks/kaggle_<m>_bootstrap.py  the cell, as plain text
  notebooks/kaggle_<m>.ipynb         the same cell in a notebook (to import)

    python scripts/build_kaggle_notebook.py --milestone j2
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

# Everything a Kaggle run needs, relative to the repository root: the whole
# Python package, every script and test, and the C runtime, so any milestone
# driver runs from the same archive.
EMBED_PATTERNS = [
    "pyproject.toml",
    "splits/summary.json",
    "tools/kwsatt/**/*.py",
    "scripts/*.py",
    "tests/python/*.py",
    "tests/c/*.c",
    "tests/c/*.h",
    "runtime/include/ta/*.h",
    "runtime/src/*.c",
    "apps/*.c",
]


def embedded_files() -> list[str]:
    files = set()
    for pattern in EMBED_PATTERNS:
        files.update(p.relative_to(REPO).as_posix() for p in REPO.glob(pattern) if p.is_file())
    return sorted(files)


EMBEDDED = embedded_files()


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


def bootstrap_cell(archive: bytes, commit: str, driver: str = "kaggle_j1.py") -> str:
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
        f'sys.argv = ["{driver}"]\n'
        f'runpy.run_path("{WORKDIR}/scripts/{driver}", run_name="__main__")\n'
    )


def notebook(cell: str, commit: str, milestone: str) -> dict:
    intro = (
        f"# kws-attention-256k: milestone {milestone[1:]} on Kaggle\n\n"
        f"The cell below carries the code of the private repository at commit `{commit}` and runs "
        f"`scripts/kaggle_{milestone}.py`; that script says what the run does.\n\n"
        "Settings needed: **Accelerator = GPU**, **Internet = on**."
    )
    return {"cells": [{"cell_type": "markdown", "metadata": {}, "source": intro.splitlines(keepends=True)},
                      {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                       "source": cell.splitlines(keepends=True)}],
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--milestone", default="j1", choices=["j1", "j2"])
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
    driver = f"kaggle_{args.milestone}.py"
    cell = bootstrap_cell(archive, commit, driver)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / f"kaggle_{args.milestone}_bootstrap.py").write_bytes(cell.encode("ascii"))
    (args.out_dir / f"kaggle_{args.milestone}.ipynb").write_bytes(
        (json.dumps(notebook(cell, commit, args.milestone), indent=1) + "\n").encode("utf-8"))
    print(f"commit {commit}, {len(files)} files, archive {len(archive)} bytes, "
          f"sha256 {hashlib.sha256(archive).hexdigest()}, cell {len(cell)} characters")
    return 0


if __name__ == "__main__":
    sys.exit(main())
