"""The Kaggle notebook must carry the files byte for byte."""

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "build_kaggle_notebook.py"
spec = importlib.util.spec_from_file_location("build_kaggle_notebook", SCRIPT)
nbmod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nbmod)


def test_round_trip_keeps_files_identical():
    files = {
        "tools/a.py": "x = 1\n\n\ndef f():\n    return '%%writefile'\n",
        "splits/s.json": '{"a": 1}\n',
        "empty.py": "",
    }
    back = nbmod.extract(nbmod.build(files, "abc1234"))
    for rel, content in files.items():
        assert back.get(rel) == content, f"ECHEC {rel} : obtenu {back.get(rel)!r}, attendu {content!r}"
    assert set(back) == set(files), f"ECHEC fichiers : obtenu {sorted(back)}, attendu {sorted(files)}"


def test_commit_is_written_in_the_notebook():
    nb = nbmod.build({"a.py": "pass\n"}, "deadbee")
    text = "".join("".join(c["source"]) for c in nb["cells"])
    assert 'COMMIT = "deadbee"' in text, "ECHEC le commit n'apparait pas dans le notebook"


def test_every_embedded_file_exists():
    root = SCRIPT.parents[1]
    missing = [p for p in nbmod.EMBEDDED if not (root / p).is_file()]
    assert not missing, f"ECHEC fichiers embarques absents : {missing}"
