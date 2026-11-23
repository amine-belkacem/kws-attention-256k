"""Training utilities shared by every model of the comparison.

Choices worth knowing:
  * Unknown words outnumber keywords about 1.8 to 1 in train. Each epoch I keep
    all keyword and silence clips and draw a fresh random subset of unknown
    clips, sized at 10 % of the keyword clips (the protocol of the dataset
    paper). A new subset every epoch means the model still sees all the
    unknown words over training.
  * Validation, used only to pick the best epoch, is rebalanced the same way
    once with a fixed seed, so the best epoch isn't chosen on a set that is
    60 % unknown words. The official test set is already balanced.
  * Features are precomputed, so augmentation happens on the log-mel: a time
    shift of up to +/-100 ms (5 frames), filled with the silence level, plus one
    time mask and one frequency mask (SpecAugment-style). There is no
    background-noise mixing, which the original papers do on the waveform.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .dataset import KEYWORDS, LABEL_INDEX, SILENCE, UNKNOWN
from .features import LOG_FLOOR

UNKNOWN_FRACTION = 0.10
KEYWORD_IDS = np.array([LABEL_INDEX[k] for k in KEYWORDS])
UNKNOWN_ID = LABEL_INDEX[UNKNOWN]
SILENCE_ID = LABEL_INDEX[SILENCE]


@dataclass
class Split:
    x: np.ndarray  # float32 (n, frames, mels), raw log-mel
    y: np.ndarray  # int64 (n,)


def load_split(path: Path) -> Split:
    with np.load(path) as z:
        return Split(z["x"], z["y"].astype(np.int64))


@dataclass
class Normaliser:
    """Per-mel-band mean and std, computed on the training split only."""

    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray) -> "Normaliser":
        mean = x.mean(axis=(0, 1), dtype=np.float64)
        std = x.std(axis=(0, 1), dtype=np.float64)
        if np.any(std <= 0):
            raise ValueError("a mel band has zero variance in the training set")
        return cls(mean.astype(np.float32), std.astype(np.float32))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return ((x - self.mean) / self.std).astype(np.float32)

    @property
    def floor(self) -> np.ndarray:
        """Normalised value of digital silence, per band (used as shift fill)."""
        return ((np.log(LOG_FLOOR) - self.mean) / self.std).astype(np.float32)


def balanced_indices(y: np.ndarray, rng: np.random.Generator,
                     unknown_fraction: float = UNKNOWN_FRACTION) -> np.ndarray:
    """All keyword and silence indices, plus ceil(fraction * n_keywords) unknown
    indices drawn without replacement. Returned shuffled."""
    is_kw = np.isin(y, KEYWORD_IDS)
    unknown = np.flatnonzero(y == UNKNOWN_ID)
    n_unknown = min(len(unknown), math.ceil(unknown_fraction * int(is_kw.sum())))
    keep = np.concatenate([
        np.flatnonzero(is_kw | (y == SILENCE_ID)),
        rng.choice(unknown, size=n_unknown, replace=False),
    ])
    rng.shuffle(keep)
    return keep


def time_shift(x: torch.Tensor, shifts: torch.Tensor, fill: torch.Tensor) -> torch.Tensor:
    """Shift each example along time by shifts[i] frames (positive = later),
    filling the uncovered frames with `fill` (shape (mels,))."""
    n, t, _ = x.shape
    src = torch.arange(t).unsqueeze(0) - shifts.unsqueeze(1)  # (n, t) source frame per output frame
    valid = (src >= 0) & (src < t)
    gathered = torch.gather(x, 1, src.clamp(0, t - 1).unsqueeze(-1).expand_as(x))
    return torch.where(valid.unsqueeze(-1), gathered, fill.expand_as(x))


class Augment:
    def __init__(self, fill: np.ndarray, max_shift: int = 5, max_time_mask: int = 8,
                 max_freq_mask: int = 6) -> None:
        self.fill = torch.from_numpy(fill)
        self.max_shift = max_shift
        self.max_time_mask = max_time_mask
        self.max_freq_mask = max_freq_mask

    def __call__(self, x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
        n, t, f = x.shape
        shifts = torch.randint(-self.max_shift, self.max_shift + 1, (n,), generator=gen)
        x = time_shift(x, shifts, self.fill)
        # One time mask and one frequency mask per example, set to 0 (= band mean).
        tw = torch.randint(0, self.max_time_mask + 1, (n, 1), generator=gen)
        t0 = (torch.rand((n, 1), generator=gen) * (t - tw + 1)).long()
        fw = torch.randint(0, self.max_freq_mask + 1, (n, 1), generator=gen)
        f0 = (torch.rand((n, 1), generator=gen) * (f - fw + 1)).long()
        tt = torch.arange(t).unsqueeze(0)
        ff = torch.arange(f).unsqueeze(0)
        tmask = (tt >= t0) & (tt < t0 + tw)
        fmask = (ff >= f0) & (ff < f0 + fw)
        mask = tmask.unsqueeze(-1) | fmask.unsqueeze(1)
        return x.masked_fill(mask, 0.0)


@torch.no_grad()
def predict(model: nn.Module, x: np.ndarray, batch: int = 512) -> np.ndarray:
    model.eval()
    out = [model(torch.from_numpy(x[i:i + batch])).argmax(dim=1).numpy() for i in range(0, len(x), batch)]
    return np.concatenate(out)


def confusion(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    m = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(m, (y_true, y_pred), 1)
    return m


def train_epoch(model: nn.Module, opt: torch.optim.Optimizer, sched, x: np.ndarray, y: np.ndarray,
                idx: np.ndarray, augment: Augment, gen: torch.Generator, batch: int) -> float:
    model.train()
    loss_fn = nn.CrossEntropyLoss()
    total, count = 0.0, 0
    for i in range(0, len(idx), batch):
        b = idx[i:i + batch]
        xb = augment(torch.from_numpy(x[b]), gen)
        yb = torch.from_numpy(y[b])
        loss = loss_fn(model(xb), yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        total += float(loss.detach()) * len(b)
        count += len(b)
    return total / count
