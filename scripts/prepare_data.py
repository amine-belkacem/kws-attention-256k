"""Download (optional), verify, extract Speech Commands v2, then write the split
manifests and the log-mel features.

    python scripts/prepare_data.py --data data            # archives already in data/raw
    python scripts/prepare_data.py --data data --download # fetch them first

Outputs (all under --data, none of it committed):
    extracted/train/...            main archive
    extracted/test/...             official test archive
    manifests/{train,validation,test}.csv
    features/{split}.npz           x: float32 (n, 49, 40), y: int8 (n,)
and, committed, splits/summary.json with the counts and manifest hashes so
anyone can check they rebuilt exactly the same splits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np

from kwsatt.dataset import (
    LABEL_INDEX,
    LABELS,
    TEST_ARCHIVE,
    TRAIN_ARCHIVE,
    Archive,
    build_test_manifest,
    build_train_val_manifest,
    extract,
    load_clip,
    read_manifest,
    verify_archive,
    write_manifest,
)
from kwsatt.features import LogMel

REPO = Path(__file__).resolve().parent.parent


def download(archive: Archive, dest: Path) -> None:
    if dest.exists():
        print(f"  {dest.name} already present")
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  downloading {archive.url} ({archive.size / 1e9:.2f} GB)")
    urllib.request.urlretrieve(archive.url, tmp)
    tmp.rename(dest)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compute_features(root: Path, manifest: Path, out: Path) -> None:
    entries = read_manifest(manifest)
    front_end = LogMel()
    n_frames = front_end.cfg.n_frames(16_000)
    x = np.empty((len(entries), n_frames, front_end.cfg.n_mels), dtype=np.float32)
    y = np.empty(len(entries), dtype=np.int8)
    t0 = time.perf_counter()
    for i, e in enumerate(entries):
        x[i] = front_end(load_clip(root, e))
        y[i] = LABEL_INDEX[e.label]
        if (i + 1) % 10_000 == 0:
            print(f"    {i + 1}/{len(entries)}  ({time.perf_counter() - t0:.0f} s)")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, x=x, y=y)
    print(f"  {out.name}: {x.shape}, {time.perf_counter() - t0:.0f} s")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=REPO / "data")
    ap.add_argument("--download", action="store_true", help="fetch the archives if missing")
    ap.add_argument("--seed", type=int, default=0, help="seed for the silence windows")
    ap.add_argument("--skip-features", action="store_true")
    args = ap.parse_args()

    raw = args.data / "raw"
    train_root = args.data / "extracted" / "train"
    test_root = args.data / "extracted" / "test"

    print("1/4 archives")
    for archive in (TRAIN_ARCHIVE, TEST_ARCHIVE):
        path = raw / archive.filename
        if args.download:
            raw.mkdir(parents=True, exist_ok=True)
            download(archive, path)
        if not path.exists():
            print(f"missing {path}; rerun with --download", file=sys.stderr)
            return 1
        verify_archive(path, archive)
        print(f"  {archive.filename}: size and sha256 OK")

    print("2/4 extraction")
    for archive, root in ((TRAIN_ARCHIVE, train_root), (TEST_ARCHIVE, test_root)):
        if (root / ".extracted").exists():
            print(f"  {root} already extracted")
            continue
        extract(raw / archive.filename, root)
        (root / ".extracted").write_text(archive.sha256)
        print(f"  {root} done")

    print("3/4 manifests")
    manifests = args.data / "manifests"
    train_val = build_train_val_manifest(train_root, seed=args.seed)
    test = build_test_manifest(test_root)
    summary: dict[str, object] = {"labels": list(LABELS), "seed": args.seed, "splits": {}}
    for split in ("train", "validation", "test"):
        entries = [e for e in (test if split == "test" else train_val) if e.split == split]
        path = manifests / f"{split}.csv"
        write_manifest(entries, path)
        counts = Counter(e.label for e in entries)
        summary["splits"][split] = {  # type: ignore[index]
            "clips": len(entries),
            "per_label": {lab: counts.get(lab, 0) for lab in LABELS},
            "manifest_sha256": file_sha256(path),
        }
        print(f"  {split}: {len(entries)} clips")
    (REPO / "splits").mkdir(exist_ok=True)
    (REPO / "splits" / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    if args.skip_features:
        return 0
    print("4/4 log-mel features")
    for split in ("train", "validation", "test"):
        root = test_root if split == "test" else train_root
        compute_features(root, manifests / f"{split}.csv", args.data / "features" / f"{split}.npz")
    return 0


if __name__ == "__main__":
    sys.exit(main())
