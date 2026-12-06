"""Build notebooks/kaggle_j1.ipynb, the notebook that runs milestone 1 on a
Kaggle GPU.

The repository is private, so Kaggle can't clone it. Instead the notebook
carries a copy of the files it needs, one %%writefile cell per file, and the
commit they were taken from. To keep that claim true, the build refuses to run
when any embedded file differs from HEAD (unless --allow-dirty, for trying
things out).

    python scripts/build_kaggle_notebook.py
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "notebooks" / "kaggle_j1.ipynb"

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
    "tests/python/test_features.py",
    "tests/python/test_dataset.py",
    "tests/python/test_dscnn_quant.py",
    "splits/summary.json",
]


def git(*args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=REPO, text=True).strip()


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text: str, raw: bool = False) -> dict:
    """raw=True keeps the text untouched (embedded files must stay byte for byte)."""
    body = text if raw else text.strip("\n")
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": body.splitlines(keepends=True)}


def build(files: dict[str, str], commit: str) -> dict:
    """Notebook JSON for the given {relative path: content} and commit id."""
    cells = [
        md(f"""
# kws-attention-256k: milestone 1 on Kaggle

DS-CNN baseline on Speech Commands v2, float training then int8 QAT, seeds 0-2.
The code below is a copy of the private GitHub repository at commit `{commit}`;
no experiment logic lives in the notebook itself, it only writes the files and
runs the same scripts I run locally.

Settings needed: **Accelerator = GPU**, **Internet = on** (to download the dataset).
Results go to `/kaggle/working/results/` and are zipped at the end.
"""),
        code(f"""
COMMIT = "{commit}"
SEEDS = [0, 1, 2]
WORKDIR = "/tmp/kws"            # code + data, not part of the saved output
DATA = WORKDIR + "/data"
OUT = "/kaggle/working/results"
"""),
        code("""
!nvidia-smi --query-gpu=name,memory.total --format=csv
!python --version
!nproc
!free -g | head -2
!df -h /tmp | tail -1
"""),
        code("""
import os
dirs = {os.path.dirname(p) for p in """ + json.dumps(sorted(files)) + """}
for d in dirs:
    os.makedirs(os.path.join(WORKDIR, d), exist_ok=True)
os.makedirs(OUT, exist_ok=True)
open(f"{OUT}/commit.txt", "w").write(COMMIT + "\\n")
"""),
    ]
    for rel in sorted(files):
        cells.append(code(f"%%writefile {{WORKDIR}}/{rel}\n" + files[rel], raw=True))
    cells += [
        code("""
# Torch with CUDA is preinstalled; the package itself is installed without dependencies.
!pip install -q pytest
!cd {WORKDIR} && pip install -q -e . --no-deps
!pip list 2>/dev/null | grep -iE "^(torch|numpy|matplotlib|pytest) "
"""),
        code("""
# Same Python test suite as the GitHub CI, on the Kaggle environment.
!cd {WORKDIR} && python -m pytest -q -p no:warnings
"""),
        code("""
# Download (2.5 GB), SHA-256 check, extraction, manifests, log-mel features.
# The committed split summary is kept aside first: the rebuilt splits must match it exactly.
!cp {WORKDIR}/splits/summary.json {WORKDIR}/splits/summary_expected.json
!cd {WORKDIR} && python -u scripts/prepare_data.py --data {DATA} --download
"""),
        code("""
import json
expected = json.load(open(f"{WORKDIR}/splits/summary_expected.json"))
rebuilt = json.load(open(f"{WORKDIR}/splits/summary.json"))
for split in ("train", "validation", "test"):
    e, r = expected["splits"][split], rebuilt["splits"][split]
    assert e == r, f"ECHEC split {split}: rebuilt {r['clips']} clips / {r['manifest_sha256']}, " \\
                   f"expected {e['clips']} / {e['manifest_sha256']}"
    print(f"{split}: {r['clips']} clips, manifest identical to the committed one")
"""),
        code("""
# Smoke test on the GPU before the real runs (results thrown away).
!cd {WORKDIR} && python -u scripts/train_dscnn.py --seed 99 --epochs 1 --qat-epochs 1 --freeze-observers 0 \\
    --max-train-clips 6000 --device cuda --data {DATA}/features --out /tmp/smoke
"""),
        code("""
# The campaign: 30 float epochs + 8 QAT epochs per seed. A finished seed is skipped on a rerun.
import os, subprocess
os.environ["KWSATT_GIT_COMMIT"] = COMMIT
for seed in SEEDS:
    if os.path.exists(f"{OUT}/j1/dscnn_seed{seed}.json"):
        print(f"seed {seed} already done"); continue
    with open(f"{OUT}/j1_seed{seed}.log", "w") as log:
        proc = subprocess.run(["python", "-u", "scripts/train_dscnn.py", "--seed", str(seed), "--device", "cuda",
                               "--data", f"{DATA}/features", "--out", f"{OUT}/j1"],
                              cwd=WORKDIR, stdout=log, stderr=subprocess.STDOUT)
    print(open(f"{OUT}/j1_seed{seed}.log").read()[-400:])
    assert proc.returncode == 0, f"seed {seed} failed, see j1_seed{seed}.log"
"""),
        code("""
!cd {WORKDIR} && python scripts/report_j1.py --results {OUT}/j1 --figures {OUT}/figures
!cd /kaggle/working && zip -qr results_j1.zip results && ls -la results_j1.zip
"""),
    ]
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                        "name": "python3"},
                                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 5}


def extract(notebook: dict) -> dict[str, str]:
    """Inverse of build for the embedded files (used by the tests)."""
    files = {}
    prefix = "%%writefile {WORKDIR}/"
    for cell in notebook["cells"]:
        src = "".join(cell["source"])
        if cell["cell_type"] == "code" and src.startswith(prefix):
            first, _, body = src.partition("\n")
            files[first[len(prefix):]] = body
    return files


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    dirty = git("status", "--porcelain", "--", *EMBEDDED)
    if dirty and not args.allow_dirty:
        print("embedded files differ from HEAD, commit first:\n" + dirty, file=sys.stderr)
        return 1
    commit = git("rev-parse", "--short", "HEAD") + ("-dirty" if dirty else "")
    files = {rel: (REPO / rel).read_text(encoding="utf-8") for rel in EMBEDDED}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(build(files, commit), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{args.out} written, {len(files)} files embedded, commit {commit}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
