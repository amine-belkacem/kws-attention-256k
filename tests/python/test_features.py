"""Front-end tests. Each expected value is derived by hand in the comment."""

import numpy as np
import pytest

from kwsatt.audio import read_wav, write_wav
from kwsatt.features import (
    LOG_FLOOR,
    LogMel,
    LogMelConfig,
    hann_periodic,
    hz_to_mel,
    mel_filterbank,
    mel_to_hz,
    pad_or_trim,
)


def close(got, expected, tol, label):
    assert abs(got - expected) <= tol, f"ECHEC {label} : obtenu {got}, attendu {expected} (tol {tol})"


def test_hz_to_mel_reference_points():
    # 700 Hz: 2595 * log10(1 + 700/700) = 2595 * log10(2) = 2595 * 0.30103 = 781.17
    close(float(hz_to_mel(700.0)), 781.17, 0.01, "mel(700 Hz)")
    # 0 Hz: log10(1) = 0
    close(float(hz_to_mel(0.0)), 0.0, 1e-12, "mel(0 Hz)")
    # 1000 Hz: 1 + 1000/700 = 2.428571, log10(2.428571) = 0.385350, * 2595 = 999.98
    close(float(hz_to_mel(1000.0)), 999.99, 0.02, "mel(1000 Hz)")


def test_mel_round_trip():
    f = np.array([20.0, 440.0, 1000.0, 7600.0])
    back = mel_to_hz(hz_to_mel(f))
    assert np.allclose(back, f, rtol=0, atol=1e-9), f"ECHEC aller-retour : obtenu {back}, attendu {f}"


def test_frame_count_for_one_second():
    # (16000 - 640) // 320 + 1 = 15360 // 320 + 1 = 48 + 1 = 49
    got = LogMelConfig().n_frames(16_000)
    assert got == 49, f"ECHEC trames pour 1 s : obtenu {got}, attendu 49"
    # 8 s: (128000 - 640) // 320 + 1 = 398 + 1 = 399  (used later for the long-context runs)
    got8 = LogMelConfig().n_frames(128_000)
    assert got8 == 399, f"ECHEC trames pour 8 s : obtenu {got8}, attendu 399"
    assert LogMelConfig().n_frames(639) == 0


def test_hann_periodic_values():
    # w[k] = 0.5 - 0.5 cos(2 pi k / N), N = 4 -> k=0: 0, k=1: 0.5, k=2: 1, k=3: 0.5
    w = hann_periodic(4)
    assert np.allclose(w, [0.0, 0.5, 1.0, 0.5]), f"ECHEC Hann N=4 : obtenu {w}, attendu [0, .5, 1, .5]"


def test_filterbank_shape_and_coverage():
    fb = mel_filterbank(LogMelConfig())
    assert fb.shape == (40, 513), f"ECHEC forme : obtenu {fb.shape}, attendu (40, 513)"
    assert (fb >= 0).all(), "ECHEC poids negatif dans le banc de filtres"
    empty = np.flatnonzero(fb.sum(axis=1) == 0)
    assert empty.size == 0, f"ECHEC bandes vides : obtenu {empty.tolist()}, attendu []"


def test_filterbank_weights_at_1000_hz():
    # Mel points: linspace(mel(20)=31.748, mel(7600)=2786.978, 42), step 67.2007.
    # Point 14 = 31.748 + 14 * 67.2007 = 972.56 mel -> 959.13 Hz
    # Point 15 = 31.748 + 15 * 67.2007 = 1039.76 mel -> 1061.07 Hz
    # FFT bin 64 sits exactly at 64 * 16000 / 1024 = 1000 Hz.
    # Band 13 (points 13-14-15) is falling there: (1061.07 - 1000) / (1061.07 - 959.13) = 0.599
    # Band 14 (points 14-15-16) is rising there:  (1000 - 959.13) / (1061.07 - 959.13) = 0.401
    fb = mel_filterbank(LogMelConfig())
    close(fb[13, 64], 0.599, 0.001, "poids bande 13 a 1000 Hz")
    close(fb[14, 64], 0.401, 0.001, "poids bande 14 a 1000 Hz")
    others = np.delete(fb[:, 64], [13, 14])
    assert (others == 0).all(), f"ECHEC autres bandes a 1000 Hz : obtenu {others.max()}, attendu 0"


def test_sine_1000_hz_peaks_in_band_13():
    # From the weights above, a 1 kHz tone puts most energy in band 13.
    t = np.arange(16_000) / 16_000
    lm = LogMel()(0.5 * np.sin(2 * np.pi * 1000 * t))
    assert lm.shape == (49, 40), f"ECHEC forme : obtenu {lm.shape}, attendu (49, 40)"
    got = int(lm.mean(axis=0).argmax())
    assert got == 13, f"ECHEC bande dominante : obtenu {got}, attendu 13"


def test_silence_hits_the_floor():
    # All-zero input -> zero energy -> log(1e-6) = -13.8155 everywhere.
    lm = LogMel()(np.zeros(16_000))
    expected = np.float32(np.log(LOG_FLOOR))
    assert np.all(lm == expected), f"ECHEC silence : obtenu {lm.min()}..{lm.max()}, attendu {expected}"


def test_pad_or_trim():
    x = np.ones(8000)
    y = pad_or_trim(x)
    assert len(y) == 16_000 and y[7999] == 1 and y[8000] == 0, "ECHEC bourrage de zeros apres 0,5 s"
    z = pad_or_trim(np.ones(20_000))
    assert len(z) == 16_000, f"ECHEC coupe : obtenu {len(z)}, attendu 16000"


def test_rejects_short_or_stereo_input():
    with pytest.raises(ValueError):
        LogMel()(np.zeros(100))
    with pytest.raises(ValueError):
        LogMel()(np.zeros((2, 16_000)))


def test_wav_round_trip(tmp_path):
    # 0.5 * 32768 = 16384 exactly, so 0.5 survives the 16-bit round trip.
    x = np.array([0.0, 0.5, -0.5, -1.0])
    write_wav(tmp_path / "a.wav", x)
    y = read_wav(tmp_path / "a.wav")
    assert np.array_equal(y, x), f"ECHEC aller-retour WAV : obtenu {y}, attendu {x}"


def test_wav_wrong_rate_is_rejected(tmp_path):
    write_wav(tmp_path / "b.wav", np.zeros(10), rate=8000)
    with pytest.raises(ValueError, match="8000 Hz"):
        read_wav(tmp_path / "b.wav")
