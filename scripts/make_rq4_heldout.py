"""Build data/rq4_heldout.jsonl: the 200 held-out MATH test problems used for RQ2 and RQ4.

The repository commits only their ids and a checksum (data/rq4_heldout_ids.json), not the problem
texts. By default this rebuilds the file from those ids and the public MATH test split and checks
the checksum. With --select it also reruns the original random selection (levels 3-5, no MATH-500
overlap, seed 0) and checks that it picks the same ids.

    PYTHONPATH=. python scripts/make_rq4_heldout.py [--select]
"""

import json
import sys

from ssgrpo.data import RQ4_HELDOUT_IDS_PATH, build_rq4_heldout, make_rq4_heldout

if __name__ == "__main__":
    path = build_rq4_heldout()
    print(f"wrote {path} (sha256 matches {RQ4_HELDOUT_IDS_PATH.name})")
    if "--select" in sys.argv:
        ids = [r["id"] for r in make_rq4_heldout(n=200, seed=0)]
        expected = json.loads(RQ4_HELDOUT_IDS_PATH.read_text())["ids"]
        print("selection rerun gives the committed ids:", ids == expected)
        sys.exit(0 if ids == expected else 1)
