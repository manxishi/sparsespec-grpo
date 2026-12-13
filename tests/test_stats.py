"""ssgrpo/stats.py on synthetic data with known effects."""

import math
import random

import pytest

from ssgrpo import stats as S

pytest.importorskip("scipy")


def test_per_prompt_and_pairing():
    rows = [{"id": "a", "reward": 1.0, "lp": -2.0, "nt": 4}, {"id": "a", "reward": 0.0, "lp": -1.0, "nt": 2}, {"id": "b", "reward": 1.0, "lp": -3.0, "nt": 3}]
    assert S.per_prompt(rows, "reward") == {"a": 0.5, "b": 1.0}
    assert S.per_prompt(rows, "lp", "nt") == {"a": -0.5, "b": -1.0}
    assert S.paired_diffs({"a": 1.0, "b": 2.0, "c": 5.0}, {"b": 1.5, "a": 0.0}) == [1.0, 0.5]
    with pytest.raises(ValueError):
        S.paired_diffs({"a": 1}, {"b": 1})


def test_tost_known_cases():
    rng = random.Random(0)
    same = [rng.gauss(0.0, 0.1) for _ in range(200)]
    r = S.tost_paired(same, margin=0.05)
    assert r.equivalent and r.ci[0] > -0.05 and r.ci[1] < 0.05 and r.p < 0.05
    shifted = [d + 0.08 for d in same]  # true diff 0.08 > margin
    assert not S.tost_paired(shifted, margin=0.05).equivalent
    noisy = [rng.gauss(0.0, 1.0) for _ in range(20)]  # too noisy to show equivalence
    assert not S.tost_paired(noisy, margin=0.05).equivalent
    # CI matches the t interval
    r = S.tost_paired([0.0, 1.0, 2.0], margin=10.0, alpha=0.05)
    assert abs(r.mean - 1.0) < 1e-12 and abs(r.se - 1 / math.sqrt(3)) < 1e-12
    assert abs(r.ci[1] - (1 + 2.919986 / math.sqrt(3))) < 1e-5


def test_tost_zero_variance():
    assert S.tost_paired([0.0] * 10, margin=0.01).equivalent
    assert not S.tost_paired([0.02] * 10, margin=0.01).equivalent


def test_tost_type1_error_at_margin():
    """True diff exactly at the margin: TOST rejects at most ~alpha of the time."""
    rng = random.Random(1)
    rej = sum(S.tost_paired([rng.gauss(0.05, 0.2) for _ in range(100)], margin=0.05).equivalent for _ in range(400))
    assert rej / 400 < 0.08


def test_power_and_mde_consistent():
    sd, n = 0.2, 200
    m = S.mde(sd, n)
    assert abs(S.tost_power(sd, n, m) - 0.8) < 0.02
    assert S.tost_power(sd, n, 2 * m) > 0.99 and S.tost_power(sd, n, 0.5 * m) < 0.3
    # empirical power at the MDE
    rng = random.Random(2)
    hits = sum(S.tost_paired([rng.gauss(0, sd) for _ in range(n)], margin=m).equivalent for _ in range(300))
    assert 0.7 < hits / 300 < 0.9


def test_accuracy_sd_formula_by_simulation():
    rng = random.Random(3)
    p = [rng.choice([0.0, 0.1, 0.5, 0.9, 1.0]) for _ in range(300)]
    k = 8
    d = [sum(rng.random() < pi for _ in range(k)) / k - sum(rng.random() < pi for _ in range(k)) / k for pi in p]
    emp = math.sqrt(sum(x * x for x in d) / len(d))
    assert abs(emp - S.accuracy_diff_sd(p, k)) / S.accuracy_diff_sd(p, k) < 0.15
    out = S.required_samples(p, margin=0.02)
    assert out[16]["mde"] < out[8]["mde"] < out[4]["mde"]
