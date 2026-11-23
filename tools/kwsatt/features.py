"""Log-mel front end, written with NumPy only.

I did not use torchaudio or librosa here on purpose: the same front end has to
be rewritten in C for the live demo at the end, and that is much easier when
every step (framing, window, FFT size, mel formula) is visible in ~60 lines.

Settings (same frame/hop as the DS-CNN of "Hello Edge", Zhang et al. 2017):
  16 kHz audio, 1 s clips -> 16000 samples
  frame 40 ms = 640 samples, hop 20 ms = 320 samples
  -> (16000 - 640) // 320 + 1 = 49 frames
  periodic Hann window, zero-padded to a 1024-point FFT -> 513 bins
  40 triangular mel bands between 20 Hz and 7600 Hz, HTK mel formula
  natural log of the band energy, floored at LOG_FLOOR
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SAMPLE_RATE = 16_000
CLIP_SAMPLES = 16_000
LOG_FLOOR = 1e-6


@dataclass(frozen=True)
class LogMelConfig:
    sample_rate: int = SAMPLE_RATE
    frame_length: int = 640
    hop_length: int = 320
    n_fft: int = 1024
    n_mels: int = 40
    f_min: float = 20.0
    f_max: float = 7600.0

    def __post_init__(self) -> None:
        if self.frame_length > self.n_fft:
            raise ValueError(f"frame_length {self.frame_length} > n_fft {self.n_fft}")
        if not 0.0 <= self.f_min < self.f_max <= self.sample_rate / 2:
            raise ValueError(f"bad band [{self.f_min}, {self.f_max}] for fs={self.sample_rate}")

    @property
    def n_bins(self) -> int:
        return self.n_fft // 2 + 1

    def n_frames(self, n_samples: int) -> int:
        if n_samples < self.frame_length:
            return 0
        return (n_samples - self.frame_length) // self.hop_length + 1


def hz_to_mel(f: np.ndarray | float) -> np.ndarray:
    """HTK formula: mel = 2595 * log10(1 + f / 700)."""
    return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=np.float64) / 700.0)


def mel_to_hz(m: np.ndarray | float) -> np.ndarray:
    return 700.0 * (10.0 ** (np.asarray(m, dtype=np.float64) / 2595.0) - 1.0)


def mel_filterbank(cfg: LogMelConfig) -> np.ndarray:
    """Triangular filters, shape (n_mels, n_bins), peak 1 at each centre frequency.

    Band m rises from mel point m to m+1 and falls back to zero at m+2, with the
    n_mels + 2 points equally spaced on the mel scale. Weights are evaluated at
    the exact frequency of each FFT bin, not rounded to bin indices, so narrow
    low bands never collapse to an all-zero row.
    """
    mel_points = np.linspace(hz_to_mel(cfg.f_min), hz_to_mel(cfg.f_max), cfg.n_mels + 2)
    hz_points = mel_to_hz(mel_points)
    bin_hz = np.arange(cfg.n_bins) * cfg.sample_rate / cfg.n_fft

    fb = np.zeros((cfg.n_mels, cfg.n_bins), dtype=np.float64)
    for m in range(cfg.n_mels):
        lo, centre, hi = hz_points[m], hz_points[m + 1], hz_points[m + 2]
        rising = (bin_hz - lo) / (centre - lo)
        falling = (hi - bin_hz) / (hi - centre)
        fb[m] = np.maximum(0.0, np.minimum(rising, falling))
    return fb


def hann_periodic(n: int) -> np.ndarray:
    k = np.arange(n)
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * k / n)


def frame_signal(x: np.ndarray, cfg: LogMelConfig) -> np.ndarray:
    n = cfg.n_frames(len(x))
    if n == 0:
        raise ValueError(f"signal of {len(x)} samples is shorter than one frame")
    idx = np.arange(cfg.frame_length)[None, :] + cfg.hop_length * np.arange(n)[:, None]
    return x[idx]


def pad_or_trim(x: np.ndarray, length: int = CLIP_SAMPLES) -> np.ndarray:
    """Zero-pad at the end (some clips are shorter than 1 s) or cut the tail."""
    if len(x) >= length:
        return x[:length]
    return np.pad(x, (0, length - len(x)))


class LogMel:
    """Callable front end; the filterbank and window are computed once."""

    def __init__(self, cfg: LogMelConfig | None = None) -> None:
        self.cfg = cfg or LogMelConfig()
        self.window = hann_periodic(self.cfg.frame_length)
        self.filterbank = mel_filterbank(self.cfg)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """float waveform in [-1, 1] -> log-mel, shape (n_frames, n_mels), float32."""
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 1:
            raise ValueError(f"expected a mono 1-D signal, got shape {x.shape}")
        frames = frame_signal(x, self.cfg) * self.window
        spectrum = np.fft.rfft(frames, n=self.cfg.n_fft, axis=1)
        power = spectrum.real**2 + spectrum.imag**2
        mel = power @ self.filterbank.T
        return np.log(np.maximum(mel, LOG_FLOOR)).astype(np.float32)
