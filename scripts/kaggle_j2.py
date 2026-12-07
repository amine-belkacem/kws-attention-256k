"""Milestone 2 driver for a Kaggle session.

  1. environment report, then the Python tests
  2. build the C runtime with gcc (-Werror) and run its tests, golden vectors included
  3. data: download, check, features, splits identical to splits/summary.json
  4. for each seed, the trained int8 DS-CNN of milestone 1 (taken from the
     milestone 1 notebook output, attached as an input), evaluated by
     scripts/eval_runtime.py: PyTorch fake-quant vs NumPy integer vs C runtime
  5. zip /kaggle/working/results

If the milestone 1 weights are not attached, the driver retrains each seed
first (about 4 minutes per seed on a T4) and says so in the output.
"""

from __future__ import annotations

import glob
import json
import os
import shutil
import sys
from pathlib import Path

WORKDIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(WORKDIR / "scripts"))
from kaggle_j1 import DATA, OUT, SEEDS, check_splits, run  # noqa: E402

CFLAGS = ["-std=c99", "-O2", "-Wall", "-Wextra", "-Wpedantic", "-Wconversion", "-Werror", "-Iruntime/include"]
RUNTIME = sorted(str(p.relative_to(WORKDIR)) for p in (WORKDIR / "runtime" / "src").glob("*.c"))


def find_weights(seed: int) -> str | None:
    hits = sorted(glob.glob(f"/kaggle/input/**/dscnn_seed{seed}_int8.pt", recursive=True))
    return hits[0] if hits else None


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "commit.txt").write_text(os.environ.get("KWSATT_GIT_COMMIT", "unknown") + "\n")
    py = sys.executable

    print("== 1/5 environment and Python tests", flush=True)
    run(["nvidia-smi", "--query-gpu=name", "--format=csv"])
    run(["gcc", "--version"])
    run([py, "-m", "pip", "install", "-q", "pytest"])
    run([py, "-m", "pip", "install", "-q", "-e", ".", "--no-deps"])
    run([py, "-m", "pytest", "-q", "-p", "no:warnings"])

    print("== 2/5 C runtime", flush=True)
    build = WORKDIR / "build"
    build.mkdir(exist_ok=True)
    run(["gcc", *CFLAGS, *RUNTIME, "apps/ta_run.c", "-o", "build/ta_run"])
    for test in ("test_arena", "test_kernels", "test_model"):
        run(["gcc", *CFLAGS, *RUNTIME, f"tests/c/{test}.c", "-o", f"build/{test}"])
    run([py, "scripts/gen_golden.py", "--out", "build/golden"])
    run(["build/test_arena"])
    run(["build/test_kernels"])
    run(["build/test_model", "build/golden"])

    print("== 3/5 data", flush=True)
    shutil.copy(WORKDIR / "splits" / "summary.json", WORKDIR / "splits" / "summary_expected.json")
    run([py, "-u", "scripts/prepare_data.py", "--data", str(DATA), "--download"], OUT / "prepare_data.log")
    check_splits()

    print("== 4/5 trained models through the C runtime", flush=True)
    provenance = {}
    for seed in SEEDS:
        weights = find_weights(seed)
        if weights is None:
            print(f"seed {seed}: milestone 1 weights not attached, retraining", flush=True)
            run([py, "-u", "scripts/train_dscnn.py", "--seed", str(seed), "--device", "cuda",
                 "--data", str(DATA / "features"), "--out", str(OUT / "j2_retrained")])
            weights = str(OUT / "j2_retrained" / f"dscnn_seed{seed}_int8.pt")
            provenance[seed] = "retrained in this run"
        else:
            provenance[seed] = f"milestone 1 output: {weights}"
        print(f"seed {seed}: {provenance[seed]}", flush=True)
        run([py, "-u", "scripts/eval_runtime.py", "--weights", weights, "--seed", str(seed),
             "--features", str(DATA / "features"), "--ta-run", "build/ta_run", "--out", str(OUT / "j2")])
    (OUT / "j2" / "provenance.json").write_text(json.dumps(provenance, indent=1) + "\n")

    print("== 5/5 archive", flush=True)
    archive = shutil.make_archive(str(OUT.parent / "results_j2"), "zip", OUT.parent, OUT.name)
    print(f"done: {archive}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
