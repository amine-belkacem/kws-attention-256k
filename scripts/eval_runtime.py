"""Milestone 2 evaluation of one trained DS-CNN: PyTorch fake-quant model vs
NumPy integer reference vs the C runtime, on the full test set.

    python scripts/eval_runtime.py --weights dscnn_seed0_int8.pt --seed 0 \
        --features data/features --ta-run build/ta_run --out results/j2

Checks (written to runtime_seed{S}.json):
  * C logits == NumPy integer logits, every value of every clip (must be 100 %)
  * top-1 agreement between the C runtime and the PyTorch fake-quant model
    (spec target >= 99.5 %), and the accuracy of each
  * planned arena peak vs peak measured by painting
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from kwsatt.blob import to_blob
from kwsatt.intmodel import from_quant_dscnn
from kwsatt.models.dscnn import DSCNN, QuantDSCNN
from kwsatt.train import Normaliser, load_split, predict


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True, help="QuantDSCNN state dict (*_int8.pt)")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--ta-run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0, help="smoke test only: first N test clips")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    train = load_split(args.features / "train.npz")
    test = load_split(args.features / "test.npz")
    norm = Normaliser.fit(train.x)  # same statistics as at training time
    del train
    if args.limit:
        test.x, test.y = test.x[:args.limit], test.y[:args.limit]
    xt = norm(test.x)

    qmodel = QuantDSCNN(DSCNN())
    qmodel.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    qmodel.eval()
    pred_fq = predict(qmodel, xt)

    t0 = time.perf_counter()
    im = from_quant_dscnn(qmodel)
    xq = np.stack([im.quantize_input(x) for x in xt])
    logits_np = np.stack([im.forward(x) for x in xq])
    t_numpy = time.perf_counter() - t0

    blob, planned = to_blob(im)
    stem = args.out / f"dscnn_seed{args.seed}"
    stem.with_suffix(".tam").write_bytes(blob)
    inputs = args.out / f"test_inputs_seed{args.seed}.bin"
    inputs.write_bytes(xq.tobytes())
    c_out = args.out / f"c_logits_seed{args.seed}.bin"
    t0 = time.perf_counter()
    run = subprocess.run([str(args.ta_run), str(stem.with_suffix(".tam")), str(inputs), str(c_out), "--measure"],
                         capture_output=True, text=True)
    if run.returncode != 0:
        print(run.stdout + run.stderr, file=sys.stderr, flush=True)
        raise SystemExit(f"ECHEC ta_run exit code {run.returncode}")
    t_c = time.perf_counter() - t0
    measured = dict(line.split() for line in run.stdout.splitlines() if " " in line and "ran" not in line)
    logits_c = np.frombuffer(c_out.read_bytes(), dtype="<i4").reshape(logits_np.shape)
    inputs.unlink()  # 9.6 MB of test inputs, rebuilt on demand

    pred_c = logits_c.argmax(axis=1)
    pred_np = logits_np.argmax(axis=1)
    y = test.y
    result = {
        "seed": args.seed,
        "weights": str(args.weights),
        "test_clips": int(len(y)),
        "c_equals_numpy_all_logits": bool(np.array_equal(logits_c, logits_np)),
        "c_numpy_logit_mismatches": int((logits_c != logits_np).sum()),
        "top1_agreement_c_vs_fakequant": float((pred_c == pred_fq).mean()),
        "top1_disagreements_c_vs_fakequant": int((pred_c != pred_fq).sum()),
        "accuracy": {"pytorch_fakequant": float((pred_fq == y).mean()), "numpy_int": float((pred_np == y).mean()),
                     "c_runtime": float((pred_c == y).mean())},
        "memory": {"planned_peak_bytes": planned,
                   "measured_peak_bytes": int(measured["measured_peak_bytes"]),
                   "guards": measured["guards"]},
        "blob_bytes": len(blob),
        "seconds": {"numpy_reference": t_numpy, "c_runtime_all_clips_incl_io": t_c},
    }
    (args.out / f"runtime_seed{args.seed}.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
