"""Train the DS-CNN baseline for one seed: float training, then BatchNorm
folding and quantization-aware training (int8). Writes

    results/j1/dscnn_seed{S}.json   accuracies, confusion matrices, timings, versions
    results/j1/dscnn_seed{S}_float.pt / _int8.pt   best state dicts (small, ~100 kB)

    python scripts/train_dscnn.py --seed 0
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from kwsatt.dataset import LABELS
from kwsatt.models.dscnn import DSCNN, QuantDSCNN, count_macs, count_params
from kwsatt.train import (Augment, Normaliser, as_tensor, balanced_indices, confusion, load_split, predict,
                          train_epoch)

REPO = Path(__file__).resolve().parent.parent
VAL_BALANCE_SEED = 1234  # fixed: the same rebalanced validation set for every run


def git_commit() -> str:
    # On Kaggle the code is embedded in the notebook, with no .git folder; the
    # notebook passes the commit it was built from.
    if os.environ.get("KWSATT_GIT_COMMIT"):
        return os.environ["KWSATT_GIT_COMMIT"]
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run_phase(model, x, y, xv, yv, val_idx, epochs, lr, augment, seed, batch, label, on_epoch=None):
    """AdamW + cosine decay per step. Keeps the state dict of the best
    validation epoch (ties: the earlier one). x is a tensor on the training
    device, y a NumPy array (used for the balanced sampling)."""
    y_dev = as_tensor(y, x.device)
    rng = np.random.default_rng(seed)
    gen = torch.Generator().manual_seed(seed)
    steps_per_epoch = -(-len(balanced_indices(y, np.random.default_rng(0))) // batch)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_epoch)
    best_acc, best_state, history = -1.0, None, []
    for epoch in range(epochs):
        if on_epoch is not None:
            on_epoch(epoch)
        t0 = time.perf_counter()
        loss = train_epoch(model, opt, sched, x, y_dev, balanced_indices(y, rng), augment, gen, batch)
        val_acc = float((predict(model, xv[val_idx]) == yv[val_idx]).mean())
        history.append({"epoch": epoch, "loss": loss, "val_acc": val_acc, "seconds": time.perf_counter() - t0})
        print(f"  [{label}] epoch {epoch + 1:2d}/{epochs}  loss {loss:.4f}  val {100 * val_acc:.2f} %"
              f"  ({history[-1]['seconds']:.0f} s)", flush=True)
        if val_acc > best_acc:
            best_acc, best_state = val_acc, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return best_acc, history


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--data", type=Path, default=REPO / "data" / "features")
    ap.add_argument("--out", type=Path, default=REPO / "results" / "j1")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--qat-epochs", type=int, default=8)
    ap.add_argument("--freeze-observers", type=int, default=2, help="last QAT epochs with frozen ranges")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--qat-lr", type=float, default=2e-4)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="cpu", help="cpu, cuda or auto")
    ap.add_argument("--max-train-clips", type=int, default=0,
                    help="smoke test only: keep the first N training clips (0 = all)")
    args = ap.parse_args()
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(args.device)

    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)

    train, val, test = (load_split(args.data / f"{s}.npz") for s in ("train", "validation", "test"))
    if args.max_train_clips:
        # random subset: the manifest is sorted by word, so the first N clips
        # would all be unknown words
        keep = np.sort(np.random.default_rng(args.seed).choice(len(train.y), args.max_train_clips, replace=False))
        train.x, train.y = train.x[keep], train.y[keep]
    norm = Normaliser.fit(train.x)
    x = as_tensor(norm(train.x), device)
    xv, xt = norm(val.x), norm(test.x)
    del train.x  # keeps peak memory under the 7 GB of my laptop
    val_idx = np.sort(balanced_indices(val.y, np.random.default_rng(VAL_BALANCE_SEED)))
    augment = Augment(norm.floor)

    model = DSCNN()
    print(f"seed {args.seed}: {count_params(model)} parameters, {count_macs(model)} MACs, device {device}",
          flush=True)
    model.to(device)
    t_start = time.perf_counter()
    val_float, hist_float = run_phase(model, x, train.y, xv, val.y, val_idx, args.epochs, args.lr,
                                      augment, args.seed, args.batch, "float")
    pred_float = predict(model, xt)

    qmodel = QuantDSCNN(model).to(device)
    freeze_from = args.qat_epochs - args.freeze_observers
    val_int8, hist_int8 = run_phase(
        qmodel, x, train.y, xv, val.y, val_idx, args.qat_epochs, args.qat_lr, augment, args.seed + 1000,
        args.batch, "qat", on_epoch=lambda e: qmodel.set_observing(e < freeze_from))
    pred_int8 = predict(qmodel, xt)

    model.cpu()
    qmodel.cpu()
    result = {
        "model": "dscnn",
        "seed": args.seed,
        "params": count_params(model),
        "macs": count_macs(model),
        "labels": list(LABELS),
        "val_balanced_clips": int(len(val_idx)),
        "float": {"val_acc": val_float, "test_acc": float((pred_float == test.y).mean()),
                  "test_confusion": confusion(test.y, pred_float, len(LABELS)).tolist(), "history": hist_float},
        "int8_qat": {"val_acc": val_int8, "test_acc": float((pred_int8 == test.y).mean()),
                     "test_confusion": confusion(test.y, pred_int8, len(LABELS)).tolist(), "history": hist_int8},
        "normaliser": {"mean": norm.mean.tolist(), "std": norm.std.tolist()},
        "config": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "env": {"torch": torch.__version__, "numpy": np.__version__, "python": platform.python_version(),
                "cpu": platform.processor(), "git_commit": git_commit(), "device": str(device),
                "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None},
        "train_seconds": time.perf_counter() - t_start,
    }
    stem = args.out / f"dscnn_seed{args.seed}"
    stem.with_suffix(".json").write_text(json.dumps(result, indent=1) + "\n")
    torch.save(model.state_dict(), f"{stem}_float.pt")
    torch.save(qmodel.state_dict(), f"{stem}_int8.pt")
    print(f"seed {args.seed}: test float {100 * result['float']['test_acc']:.2f} %, "
          f"int8 {100 * result['int8_qat']['test_acc']:.2f} %", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
