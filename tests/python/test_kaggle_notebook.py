"""The Kaggle bootstrap must carry the files byte for byte."""

import base64
import importlib.util
import re
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "build_kaggle_notebook.py"
spec = importlib.util.spec_from_file_location("build_kaggle_notebook", SCRIPT)
nbmod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nbmod)

FILES = {
    "tools/a.py": b"x = 1\n\n\ndef f():\n    return '%%writefile'\n",
    "splits/s.json": b'{"a": 1}\n',
    "empty.py": b"",
}


def test_pack_unpack_round_trip():
    back = nbmod.unpack(nbmod.pack(FILES))
    assert back == FILES, f"ECHEC aller-retour : obtenu {sorted(back)}, attendu {sorted(FILES)}"


def test_pack_is_deterministic():
    assert nbmod.pack(FILES) == nbmod.pack(dict(reversed(list(FILES.items())))), "ECHEC archive non deterministe"


def test_cell_decodes_to_the_same_archive():
    archive = nbmod.pack(FILES)
    cell = nbmod.bootstrap_cell(archive, "abc1234")
    blob = re.match(r'B = "([A-Za-z0-9+/=]+)"\n', cell)
    assert blob, "ECHEC premiere ligne de la cellule mal formee"
    assert base64.b64decode(blob.group(1)) == archive, "ECHEC le blob ne redonne pas l'archive"
    assert 'os.environ["KWSATT_GIT_COMMIT"] = "abc1234"' in cell, "ECHEC commit absent de la cellule"


def test_every_embedded_file_exists():
    root = SCRIPT.parents[1]
    missing = [p for p in nbmod.EMBEDDED if not (root / p).is_file()]
    assert not missing, f"ECHEC fichiers embarques absents : {missing}"
