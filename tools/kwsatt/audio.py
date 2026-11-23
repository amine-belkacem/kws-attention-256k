"""WAV reading with the standard library only (Speech Commands is 16-bit PCM mono)."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

INT16_SCALE = 32768.0


def read_wav(path: str | Path, expected_rate: int = 16_000) -> np.ndarray:
    """Return the samples as float64 in [-1, 1). Rejects anything that is not
    16-bit mono at `expected_rate`, rather than resampling silently."""
    with wave.open(str(path), "rb") as w:
        if w.getnchannels() != 1:
            raise ValueError(f"{path}: {w.getnchannels()} channels, expected mono")
        if w.getsampwidth() != 2:
            raise ValueError(f"{path}: {8 * w.getsampwidth()}-bit samples, expected 16-bit")
        if w.getframerate() != expected_rate:
            raise ValueError(f"{path}: {w.getframerate()} Hz, expected {expected_rate} Hz")
        raw = w.readframes(w.getnframes())
    return np.frombuffer(raw, dtype="<i2").astype(np.float64) / INT16_SCALE


def write_wav(path: str | Path, samples: np.ndarray, rate: int = 16_000) -> None:
    """Float samples in [-1, 1] -> 16-bit PCM. Used by the tests and the demo."""
    pcm = np.clip(np.round(np.asarray(samples) * INT16_SCALE), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
