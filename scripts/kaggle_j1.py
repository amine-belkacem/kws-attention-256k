"""Milestone 1 driver for a Kaggle GPU session.

Runs from the code unpacked by the bootstrap cell (see
build_kaggle_notebook.py). Every step streams its output into the notebook
log, and any failure stops the run.

  1. environment report (GPU, Python, CPU, RAM)
  2. same pytest suite as the GitHub CI
  3. download + SHA-256 check + features, then check that the rebuilt splits
     match the committed splits/summary.json exactly
  4. one-epoch smoke test on the GPU
  5. the three seeds (a finished seed is skipped on a rerun)
  6. summary, figures, results_j1.zip in /kaggle/working
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

WORKDIR = Path(__file__).resolve().parent.parent
DATA = WORKDIR / "data"
OUT = Path(os.environ.get("KWSATT_OUT", "/kaggle/working/results"))
SEEDS = [int(s) for s in os.environ.get("KWSATT_SEEDS", "0 1 2").split()]


def run(cmd: list[str], log: Path | None = None) -> None:
    """Run a command, echo its output line by line (and to `log`), stop on failure."""
    print("$", " ".join(cmd), flush=True)
    with subprocess.Popen(cmd, cwd=WORKDIR, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          bufsize=1) as proc, open(log or os.devnull, "w") as sink:
        for line in proc.stdout:
            print(line, end="", flush=True)
            sink.write(line)
    if proc.returncode != 0:
        raise SystemExit(f"ECHEC {' '.join(cmd[:3])}... exit code {proc.returncode}")


def check_splits() -> None:
    expected = json.loads((WORKDIR / "splits" / "summary_expected.json").read_text())
    rebuilt = json.loads((WORKDIR / "splits" / "summary.json").read_text())
    for split in ("train", "validation", "test"):
        e, r = expected["splits"][split], rebuilt["splits"][split]
        if e != r:
            raise SystemExit(f"ECHEC split {split}: rebuilt {r['clips']} clips / {r['manifest_sha256']}, "
                             f"expected {e['clips']} / {e['manifest_sha256']}")
        print(f"{split}: {r['clips']} clips, manifest identical to the committed one", flush=True)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "commit.txt").write_text(os.environ.get("KWSATT_GIT_COMMIT", "unknown") + "\n")
    py = sys.executable

    print("== 1/6 environment", flush=True)
    run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"])
    run([py, "--version"])
    run(["nproc"])
    run(["free", "-g"])

    print("== 2/6 tests", flush=True)
    run([py, "-m", "pip", "install", "-q", "pytest"])
    run([py, "-m", "pip", "install", "-q", "-e", ".", "--no-deps"])
    run([py, "-m", "pytest", "-q", "-p", "no:warnings"])

    print("== 3/6 data", flush=True)
    shutil.copy(WORKDIR / "splits" / "summary.json", WORKDIR / "splits" / "summary_expected.json")
    run([py, "-u", "scripts/prepare_data.py", "--data", str(DATA), "--download"], OUT / "prepare_data.log")
    check_splits()
    shutil.copy(WORKDIR / "splits" / "summary.json", OUT / "splits_summary_rebuilt.json")

    print("== 4/6 GPU smoke test", flush=True)
    run([py, "-u", "scripts/train_dscnn.py", "--seed", "99", "--epochs", "1", "--qat-epochs", "1",
         "--freeze-observers", "0", "--max-train-clips", "6000", "--device", "cuda",
         "--data", str(DATA / "features"), "--out", "/tmp/smoke"])

    print("== 5/6 campaign", flush=True)
    for seed in SEEDS:
        if (OUT / "j1" / f"dscnn_seed{seed}.json").exists():
            print(f"seed {seed} already done", flush=True)
            continue
        run([py, "-u", "scripts/train_dscnn.py", "--seed", str(seed), "--device", "cuda",
             "--data", str(DATA / "features"), "--out", str(OUT / "j1")], OUT / f"j1_seed{seed}.log")

    print("== 6/6 report", flush=True)
    run([py, "scripts/report_j1.py", "--results", str(OUT / "j1"), "--figures", str(OUT / "figures")])
    archive = shutil.make_archive(str(OUT.parent / "results_j1"), "zip", OUT.parent, OUT.name)
    print(f"done: {archive}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
