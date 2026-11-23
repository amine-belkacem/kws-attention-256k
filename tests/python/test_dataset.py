"""Split and checksum tests on a tiny fake Speech Commands tree."""

import io
import tarfile

import numpy as np
import pytest

from kwsatt.audio import write_wav
from kwsatt.dataset import (
    LABELS,
    SILENCE,
    UNKNOWN,
    Archive,
    ChecksumError,
    build_test_manifest,
    build_train_val_manifest,
    extract,
    load_clip,
    read_manifest,
    sha256_of,
    silence_offsets,
    verify_archive,
    word_to_label,
    write_manifest,
)


def make_fake_root(root):
    """3 words x 4 clips: 'yes' and 'no' are keywords, 'cat' is unknown.
    Clip 0 of each word is in validation_list, clip 1 in testing_list."""
    for word in ("yes", "no", "cat"):
        (root / word).mkdir(parents=True)
        for i in range(4):
            write_wav(root / word / f"spk{i}_nohash_0.wav", np.full(16_000, 0.01 * (i + 1)))
    (root / "_background_noise_").mkdir()
    write_wav(root / "_background_noise_" / "white.wav", np.full(10 * 16_000, 0.1))
    write_wav(root / "_background_noise_" / "pink.wav", np.full(5 * 16_000, 0.2))
    (root / "validation_list.txt").write_text("yes/spk0_nohash_0.wav\nno/spk0_nohash_0.wav\ncat/spk0_nohash_0.wav\n")
    (root / "testing_list.txt").write_text("yes/spk1_nohash_0.wav\nno/spk1_nohash_0.wav\ncat/spk1_nohash_0.wav\n")


def test_labels_order_and_mapping():
    assert len(LABELS) == 12, f"ECHEC nombre de classes : obtenu {len(LABELS)}, attendu 12"
    assert LABELS[0] == SILENCE and LABELS[1] == UNKNOWN
    assert word_to_label("yes") == "yes"
    assert word_to_label("sheila") == UNKNOWN


def test_train_val_split(tmp_path):
    make_fake_root(tmp_path)
    entries = build_train_val_manifest(tmp_path, seed=0)
    words = [e for e in entries if e.label != SILENCE]

    # 3 words x 4 clips = 12; 3 in testing_list are dropped -> 9
    # validation: clip 0 of each word -> 3 ; train: clips 2 and 3 -> 6
    n_val = sum(e.split == "validation" for e in words)
    n_train = sum(e.split == "train" for e in words)
    assert (n_train, n_val) == (6, 3), f"ECHEC train/val : obtenu {(n_train, n_val)}, attendu (6, 3)"
    assert not any("spk1_" in e.path for e in entries), "ECHEC un fichier de testing_list est present"
    assert {e.label for e in words if e.path.startswith("cat/")} == {UNKNOWN}

    # silence = ceil(10 % of keyword clips): train has 4 keyword clips -> ceil(0.4) = 1,
    # validation has 2 -> ceil(0.2) = 1
    sil = [e for e in entries if e.label == SILENCE]
    got = (sum(e.split == "train" for e in sil), sum(e.split == "validation" for e in sil))
    assert got == (1, 1), f"ECHEC silences train/val : obtenu {got}, attendu (1, 1)"


def test_silence_windows_stay_in_their_time_range():
    # 10 s file = 160000 samples, cut at 80 % = 128000.
    # train windows start in [0, 128000 - 16000 = 112000]
    # validation windows start in [128000, 160000 - 16000 = 144000]
    lengths = {"n.wav": 160_000}
    for start in (o for _, o in silence_offsets(lengths, "train", 200, seed=1)):
        assert 0 <= start <= 112_000, f"ECHEC fenetre train : obtenu {start}, attendu dans [0, 112000]"
    for start in (o for _, o in silence_offsets(lengths, "validation", 200, seed=1)):
        assert 128_000 <= start <= 144_000, f"ECHEC fenetre val : obtenu {start}, attendu dans [128000, 144000]"


def test_silence_is_deterministic():
    lengths = {"a.wav": 160_000, "b.wav": 90_000}
    a = silence_offsets(lengths, "train", 10, seed=3)
    b = silence_offsets(lengths, "train", 10, seed=3)
    assert a == b, "ECHEC meme graine, fenetres differentes"
    # round-robin over sorted names: a, b, a, b...
    assert [n for n, _ in a[:4]] == ["a.wav", "b.wav", "a.wav", "b.wav"]


def test_noise_too_short_is_an_error():
    # 1.1 s file: the train range ends at 0.88 s, shorter than a 1 s window.
    with pytest.raises(ValueError, match="too short"):
        silence_offsets({"s.wav": 17_600}, "train", 1, seed=0)


def test_manifest_round_trip_and_clip_loading(tmp_path):
    make_fake_root(tmp_path)
    entries = build_train_val_manifest(tmp_path, seed=0)
    write_manifest(entries, tmp_path / "m.csv")
    back = read_manifest(tmp_path / "m.csv")
    assert back == entries, "ECHEC aller-retour du manifeste"
    clip = load_clip(tmp_path, next(e for e in back if e.label == SILENCE))
    assert clip.shape == (16_000,), f"ECHEC longueur du silence : obtenu {clip.shape}, attendu (16000,)"


def test_test_manifest_rejects_unknown_folder(tmp_path):
    (tmp_path / "yes").mkdir()
    (tmp_path / "banana").mkdir()
    with pytest.raises(ValueError, match="banana"):
        build_test_manifest(tmp_path)


def test_sha256_known_value(tmp_path):
    # SHA-256 of the 3 bytes "abc" is the FIPS 180-2 example value.
    p = tmp_path / "abc"
    p.write_bytes(b"abc")
    expected = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    got = sha256_of(p)
    assert got == expected, f"ECHEC sha256('abc') : obtenu {got}, attendu {expected}"


def test_verify_archive(tmp_path):
    p = tmp_path / "x.tar.gz"
    p.write_bytes(b"abc")
    good = Archive("http://h/x.tar.gz", 3, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
    verify_archive(p, good)
    with pytest.raises(ChecksumError, match="bytes"):
        verify_archive(p, Archive(good.url, 4, good.sha256))
    with pytest.raises(ChecksumError, match="sha256"):
        verify_archive(p, Archive(good.url, 3, "0" * 64))


def test_extract_refuses_path_traversal(tmp_path):
    archive = tmp_path / "evil.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        data = b"x"
        info = tarfile.TarInfo("../escaped.txt")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    with pytest.raises(tarfile.TarError):
        extract(archive, tmp_path / "out")
    assert not (tmp_path / "escaped.txt").exists(), "ECHEC un fichier est sorti du dossier cible"
