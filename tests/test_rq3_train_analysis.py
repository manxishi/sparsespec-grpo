import math

import numpy as np
import pytest

from analysis.rq3_speedup import amdahl, components, geo_mean_ci, io_steps, lag1, paired_diff_ci, ratio_of_totals_ci
from analysis.train_curves import kl_per_token, rolling_mean, wilson

ROW = {"time/rollout_full_batch_s": 100.0, "time/rollout_tail_s": 50.0, "time/rollout_call_s": 150.2,
       "time/reward_s": 0.8, "time/train_fwd_bwd_s": 35.0, "time/optimizer_s": 0.1, "time/sync_s": 3.0,
       "time/other_s": 9.0, "time/step_s": 198.12}


def test_components_are_additive_and_overridable():
    c = components(ROW)
    parts = ("rollout_full", "rollout_tail", "rollout_overhead", "reward", "train", "sync", "other", "residual")
    assert sum(c[k] for k in parts) == pytest.approx(ROW["time/step_s"])
    assert c["rollout"] == pytest.approx(150.2)
    assert c["rollout_overhead"] == pytest.approx(0.2)
    assert c["train"] == pytest.approx(35.1)
    assert c["residual"] == pytest.approx(0.02)
    assert c["core"] == pytest.approx(150.2 + 0.8 + 35.1 + 3.0)
    c2 = components(ROW, full_s=90.0, tail_s=60.0)  # phases recomputed from the engine log
    assert c2["rollout"] == pytest.approx(150.2) and c2["rollout_full"] == 90.0


def test_geo_mean_of_constant_ratio_has_zero_width():
    g = geo_mean_ci([1.3] * 10)
    assert g["est"] == pytest.approx(1.3) and g["lo"] == pytest.approx(1.3) and g["hi"] == pytest.approx(1.3)
    g = geo_mean_ci([1.0, 4.0])
    assert g["est"] == pytest.approx(2.0) and g["lo"] < 2.0 < g["hi"]


def test_ratio_of_totals_weights_long_steps_and_bootstrap_brackets_it():
    num, den = [300.0, 100.0], [200.0, 100.0]
    r = ratio_of_totals_ci(num, den, n_boot=2000)
    assert r["est"] == pytest.approx(400 / 300)
    assert 1.0 <= r["lo"] <= r["est"] <= r["hi"] <= 1.5
    assert ratio_of_totals_ci(num, den, n_boot=500, seed=3) == ratio_of_totals_ci(num, den, n_boot=500, seed=3)


def test_paired_diff_and_amdahl_and_lag1():
    d = paired_diff_ci([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert d["est"] == 0.0 and d["lo"] == 0.0
    assert amdahl(0.8, 1.0) == pytest.approx(1.0)
    assert amdahl(0.8, 2.0) == pytest.approx(1 / 0.6)
    assert lag1([1, -1, 1, -1, 1, -1]) < -0.8
    assert lag1([1, 1, 1, -1, -1, -1]) > 0.3


def test_io_steps_reads_saves_and_exports_from_run_config():
    assert io_steps("baseline-vllm-seed0") >= {10, 20, 25, 30, 100}
    assert io_steps("sparsespec-seed0") == {10, 20, 30}


def test_rolling_mean_needs_a_full_window_without_nan():
    x = [float(i) for i in range(7)]
    assert rolling_mean(x, 3) == [None, 1.0, 2.0, 3.0, 4.0, 5.0, None]
    x[3] = float("nan")
    assert rolling_mean(x, 3)[2:5] == [None, None, None]


def test_wilson_and_kl():
    lo, hi = wilson(431, 500)
    assert lo < 0.862 < hi and hi - lo == pytest.approx(0.06, abs=0.005)
    assert kl_per_token([-10.0, -20.0], [-11.0, -20.5], [10, 20]) == pytest.approx(1.5 / 30)
    assert not math.isnan(kl_per_token(np.zeros(3), np.zeros(3), [1, 1, 1]))
