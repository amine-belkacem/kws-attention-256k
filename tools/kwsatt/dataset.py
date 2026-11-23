"""Google Speech Commands v2: download check, safe extraction and split manifests.

Dataset: Warden, "Speech Commands: A Dataset for Limited-Vocabulary Speech
Recognition", arXiv:1804.03209, 2018. Licence CC BY 4.0. The audio is never
committed to this repository; scripts/prepare_data.py fetches it.

Protocol (the usual 12-class task):
  * 10 keywords + "_unknown_" (the 25 other words) + "_silence_".
  * train / validation come from the main archive, using the speaker-hashed
    validation_list.txt and testing_list.txt shipped with it. Files listed in
    testing_list.txt are left out entirely.
  * test is the separate official test archive, which is already sorted into
    the 12 classes. Using it keeps my numbers comparable with papers.
  * silence for train / validation is cut from the _background_noise_ files.
    Each noise file is split in time: the first 80 % feeds train, the last
    20 % feeds validation, so no noise sample is shared between the two.
  * every unknown word is kept here; balancing happens at training time.
"""

from __future__ import annotations

import csv
import hashlib
import math
import tarfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .audio import read_wav
from .features import CLIP_SAMPLES

KEYWORDS = ("yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go")
SILENCE = "_silence_"
UNKNOWN = "_unknown_"
LABELS = (SILENCE, UNKNOWN) + KEYWORDS
LABEL_INDEX = {name: i for i, name in enumerate(LABELS)}
NOISE_DIR = "_background_noise_"


@dataclass(frozen=True)
class Archive:
    url: str
    size: int
    sha256: str

    @property
    def filename(self) -> str:
        return self.url.rsplit("/", 1)[-1]


# Sizes and SHA-256 from the TensorFlow Datasets checksum file
# (tensorflow_datasets/datasets/speech_commands/checksums.tsv), and checked
# against my own download.
TRAIN_ARCHIVE = Archive(
    url="http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz",
    size=2_428_923_189,
    sha256="af14739ee7dc311471de98f5f9d2c9191b18aedfe957f4a6ff791c709868ff58",
)
TEST_ARCHIVE = Archive(
    url="http://download.tensorflow.org/data/speech_commands_test_set_v0.02.tar.gz",
    size=112_563_277,
    sha256="cc2a00c1147c2254e9be3fa0f779d8c17421dc349b86366567a8edfa9acd51df",
)

SILENCE_FRACTION = 0.10  # silence clips = 10 % of the keyword clips of a split
NOISE_TRAIN_SHARE = 0.80


class ChecksumError(RuntimeError):
    pass


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def verify_archive(path: Path, archive: Archive) -> None:
    """Raise ChecksumError unless the file has the expected size and SHA-256."""
    size = path.stat().st_size
    if size != archive.size:
        raise ChecksumError(f"{path.name}: {size} bytes, expected {archive.size}")
    digest = sha256_of(path)
    if digest != archive.sha256:
        raise ChecksumError(f"{path.name}: sha256 {digest}, expected {archive.sha256}")


def extract(archive_path: Path, dest: Path) -> None:
    """Extract with tarfile's 'data' filter, which refuses absolute paths,
    '..' components and links pointing outside `dest`."""
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "r:gz") as tar:
        tar.extractall(dest, filter="data")


@dataclass(frozen=True)
class Entry:
    split: str
    path: str  # relative to the extracted root, with forward slashes
    label: str
    offset: int  # first sample (non-zero only for silence cut from noise)


def word_to_label(word: str) -> str:
    return word if word in KEYWORDS else UNKNOWN


def _read_list(root: Path, name: str) -> set[str]:
    path = root / name
    if not path.is_file():
        raise FileNotFoundError(f"{path} missing: is this the Speech Commands v2 root?")
    return {line.strip() for line in path.read_text().splitlines() if line.strip()}


def silence_offsets(noise_lengths: dict[str, int], split: str, count: int,
                    seed: int) -> list[tuple[str, int]]:
    """Pick `count` 1 s windows from the noise files, round-robin over files,
    inside the time range reserved for `split`. Deterministic for a given seed."""
    if split not in ("train", "validation"):
        raise ValueError(f"no silence split called {split!r}")
    rng = np.random.default_rng(seed)
    names = sorted(noise_lengths)
    picks: list[tuple[str, int]] = []
    for k in range(count):
        name = names[k % len(names)]
        n = noise_lengths[name]
        cut = int(n * NOISE_TRAIN_SHARE)
        lo, hi = (0, cut - CLIP_SAMPLES) if split == "train" else (cut, n - CLIP_SAMPLES)
        if hi < lo:
            raise ValueError(f"{name}: too short for a 1 s window in the {split} range")
        picks.append((name, int(rng.integers(lo, hi + 1))))
    return picks


def build_train_val_manifest(root: Path, seed: int = 0) -> list[Entry]:
    validation = _read_list(root, "validation_list.txt")
    testing = _read_list(root, "testing_list.txt")

    entries: list[Entry] = []
    for word_dir in sorted(p for p in root.iterdir() if p.is_dir() and p.name != NOISE_DIR):
        label = word_to_label(word_dir.name)
        for wav in sorted(word_dir.glob("*.wav")):
            rel = f"{word_dir.name}/{wav.name}"
            if rel in testing:
                continue
            split = "validation" if rel in validation else "train"
            entries.append(Entry(split, rel, label, 0))

    noise_lengths = {
        f"{NOISE_DIR}/{p.name}": len(read_wav(p)) for p in sorted((root / NOISE_DIR).glob("*.wav"))
    }
    for k, split in enumerate(("train", "validation")):
        n_keywords = sum(1 for e in entries if e.split == split and e.label in KEYWORDS)
        count = math.ceil(SILENCE_FRACTION * n_keywords)
        for name, offset in silence_offsets(noise_lengths, split, count, seed + k):
            entries.append(Entry(split, name, SILENCE, offset))
    return entries


def build_test_manifest(root: Path) -> list[Entry]:
    entries: list[Entry] = []
    for label_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        if label_dir.name not in LABEL_INDEX:
            raise ValueError(f"unexpected folder {label_dir.name!r} in the test archive")
        for wav in sorted(label_dir.glob("*.wav")):
            entries.append(Entry("test", f"{label_dir.name}/{wav.name}", label_dir.name, 0))
    return entries


def write_manifest(entries: list[Entry], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "path", "label", "offset"])
        for e in entries:
            w.writerow([e.split, e.path, e.label, e.offset])


def read_manifest(path: Path) -> list[Entry]:
    with open(path, newline="") as f:
        return [Entry(r["split"], r["path"], r["label"], int(r["offset"])) for r in csv.DictReader(f)]


def load_clip(root: Path, entry: Entry) -> np.ndarray:
    """One second of audio for a manifest entry (padded with zeros if shorter)."""
    x = read_wav(root / entry.path)
    x = x[entry.offset: entry.offset + CLIP_SAMPLES]
    if len(x) < CLIP_SAMPLES:
        x = np.pad(x, (0, CLIP_SAMPLES - len(x)))
    return x
