"""Summary table and figures for milestone 1 (DS-CNN, float vs int8 QAT).

    python scripts/report_j1.py                      # reads results/j1/dscnn_seed*.json
    python scripts/report_j1.py --results DIR --figures DIR

Writes results/j1/summary.json, results/j1/summary.md and two figures:
  figures/j1_confusion_int8.png   test confusion matrix, int8, summed over seeds
  figures/j1_val_curves.png       validation accuracy per epoch, every seed
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
# Series colours, in the order the project uses (blue and orange last).
SERIES = ["#1baf7a", "#6250d6", "#e87ba4", "#eda100", "#008300", "#2a78d6", "#eb6834"]
GREY = "#8a8986"


def mean_std(values: list[float]) -> tuple[float, float]:
    a = np.asarray(values, dtype=np.float64)
    # sample standard deviation (n - 1): with 3 seeds that's the honest one
    return float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=REPO / "results" / "j1")
    ap.add_argument("--figures", type=Path, default=REPO / "figures")
    args = ap.parse_args()

    runs = [json.loads(p.read_text()) for p in sorted(args.results.glob("dscnn_seed*.json"))]
    if not runs:
        print(f"no dscnn_seed*.json in {args.results}", file=sys.stderr)
        return 1
    labels = runs[0]["labels"]
    seeds = [r["seed"] for r in runs]

    summary = {"model": "dscnn", "seeds": seeds, "params": runs[0]["params"], "macs": runs[0]["macs"]}
    for phase in ("float", "int8_qat"):
        m, s = mean_std([r[phase]["test_acc"] for r in runs])
        summary[phase] = {"test_acc_mean": m, "test_acc_std": s,
                          "test_acc_per_seed": [r[phase]["test_acc"] for r in runs]}
    drops = [r["float"]["test_acc"] - r["int8_qat"]["test_acc"] for r in runs]
    summary["int8_drop_points_mean"], summary["int8_drop_points_std"] = (100 * v for v in mean_std(drops))
    (args.results / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")

    lines = [
        f"| DS-CNN ({summary['params']} params, {summary['macs'] / 1e6:.2f} M MACs) | test accuracy |",
        "|---|---|",
        f"| float | {100 * summary['float']['test_acc_mean']:.2f} % +/- {100 * summary['float']['test_acc_std']:.2f} |",
        f"| int8 QAT | {100 * summary['int8_qat']['test_acc_mean']:.2f} % +/- "
        f"{100 * summary['int8_qat']['test_acc_std']:.2f} |",
        f"| drop float -> int8 | {summary['int8_drop_points_mean']:.2f} +/- {summary['int8_drop_points_std']:.2f}"
        " points |",
        "",
        f"Seeds {seeds}, mean +/- sample std, official 12-class test set (4890 clips).",
    ]
    (args.results / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    args.figures.mkdir(parents=True, exist_ok=True)

    # Confusion matrix, int8, summed over seeds, normalised per true class.
    cm = sum(np.asarray(r["int8_qat"]["test_confusion"]) for r in runs)
    rate = cm / cm.sum(axis=1, keepdims=True)
    cmap = LinearSegmentedColormap.from_list("teal", ["#ffffff", SERIES[0]])
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(rate, cmap=cmap, vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if cm[i, j]:
                ax.text(j, i, f"{100 * rate[i, j]:.0f}" if rate[i, j] >= 0.005 else "<1",
                        ha="center", va="center", fontsize=7, color="black")
    ax.set_xticks(range(len(labels)), labels, rotation=60, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"DS-CNN int8 QAT, test set, {len(runs)} seeds summed (% of each true class)")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(args.figures / "j1_confusion_int8.png", dpi=150)
    plt.close(fig)

    # Validation curves: float epochs, then QAT epochs, per seed.
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for k, r in enumerate(runs):
        f = [h["val_acc"] * 100 for h in r["float"]["history"]]
        q = [h["val_acc"] * 100 for h in r["int8_qat"]["history"]]
        colour = SERIES[k % len(SERIES)]
        ax.plot(range(1, len(f) + 1), f, color=colour, label=f"seed {r['seed']} float")
        ax.plot(range(len(f) + 1, len(f) + len(q) + 1), q, color=colour, linestyle="--",
                label=f"seed {r['seed']} int8 QAT")
    n_float = len(runs[0]["float"]["history"])
    ax.axvline(n_float + 0.5, color=GREY, linewidth=1)
    ax.text(n_float + 0.7, ax.get_ylim()[0] + 1, "BN folded, QAT starts", color=GREY, fontsize=8)
    ax.set_xlabel("epoch")
    ax.set_ylabel("balanced validation accuracy (%)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(args.figures / "j1_val_curves.png", dpi=150)
    plt.close(fig)
    return 0


if __name__ == "__main__":
    sys.exit(main())
