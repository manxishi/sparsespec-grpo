import json

from ssgrpo.data import RQ4_HELDOUT_IDS_PATH


def test_heldout_ids_file():
    spec = json.loads(RQ4_HELDOUT_IDS_PATH.read_text())
    ids = spec["ids"]
    assert len(ids) == 200 and len(set(ids)) == 200
    assert all(i.startswith("test/") for i in ids) and ids == sorted(ids)
    assert len(spec["sha256"]) == 64
