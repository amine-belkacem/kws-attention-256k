"""Golden vectors for the C runtime tests (NumPy only, no torch).

A DS-CNN-shaped integer model with random weights, a few random inputs, and
the int32 logits the NumPy reference computes for them. The C test must
reproduce every logit exactly.

    python scripts/gen_golden.py --out build/golden

Writes model.tam, inputs.bin, expected.bin and meta.txt (counts and the
planned peak) into --out.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from kwsatt.blob import to_blob
from kwsatt.intmodel import random_dscnn


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--count", type=int, default=6)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    model = random_dscnn(rng)
    blob, peak = to_blob(model)
    xs = rng.integers(-127, 128, size=(args.count, *model.in_shape)).astype(np.int8)
    # one all-zero input too: only the biases flow through, a different code path in practice
    xs[-1] = 0
    logits = np.stack([model.forward(x) for x in xs]).astype("<i4")

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "model.tam").write_bytes(blob)
    (args.out / "inputs.bin").write_bytes(xs.tobytes())
    (args.out / "expected.bin").write_bytes(logits.tobytes())
    (args.out / "meta.txt").write_text(f"{args.count} {logits.shape[1]} {peak}\n")
    print(f"{args.out}: {len(blob)} byte model, {args.count} inputs, planned peak {peak} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
