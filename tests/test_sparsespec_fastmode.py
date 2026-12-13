from types import SimpleNamespace

import pytest

from ssgrpo.engine.sparsespec_fastmode import (CONFIGS, check_rollouts, compare_nll, freshness_checks,
                                               graph_sync_checks, mean_abs_gap, mean_common_prefix,
                                               nll_summary, scale_checks, temperature_checks)


def rollout(ids, reason):
    return SimpleNamespace(token_ids=ids, finish_reason=reason)


def test_configs_compare_the_new_defaults_with_the_previously_validated_mode():
    assert CONFIGS["reference"] == {"cuda_graphs": False, "async_cpu": False, "reserve": "cap", "kv_capacity": 32768}
    assert set(CONFIGS["fast"]) == {"kv_capacity"} and set(CONFIGS["fast-pressure"]) == {"kv_capacity"}
    assert CONFIGS["fast-pressure"]["kv_capacity"] < CONFIGS["fast"]["kv_capacity"]


def test_rollout_checks_accept_stop_and_cap_and_count_tokens():
    assert check_rollouts([rollout([1, 9], "stop"), rollout([1, 2, 3], "length")], 2, 3, {9}) == {
        "n": 2, "tokens": 5, "stop_count": 1}


@pytest.mark.parametrize("ids,reason", [([], "stop"), ([1, -233, 9], "stop"), ([9, 1], "length"),
                                        ([1, 2], "length"), ([1, 9], "length"), ([1, 2, 3], "stop"), ([1, 2, 3, 4], "length")])
def test_bad_rollouts_fail(ids, reason):
    with pytest.raises(ValueError):
        check_rollouts([rollout(ids, reason)], 1, 3, {9})


def test_nll_is_token_weighted_and_compared_against_a_tolerance():
    summary = nll_summary([(2.0, 4), (9.0, 6)])
    assert summary["nll_per_token"] == pytest.approx(1.1) and summary["tokens"] == 10
    assert summary["per_sequence"] == [0.5, 1.5]
    assert compare_nll(summary, {"nll_per_token": 1.05}, 0.08)["pass"]
    assert not compare_nll(summary, {"nll_per_token": 0.9}, 0.08)["pass"]
    with pytest.raises(ValueError):
        nll_summary([(1.0, 0)])


def test_freshness_needs_a_separated_stale_signature_and_in_place_on_the_cold_side():
    stale, cold = [0.25, 0.30, 0.9], [0.05, 0.06, 0.4]
    fresh = freshness_checks(stale, [0.04, 0.07, 0.5], cold, 0.92, 0.93)
    assert fresh["pass"] and fresh["median_nll"] == {"stale_signature": 0.30, "inplace": 0.07, "cold": 0.06}
    # Graphs still reading the old weights reproduce the stale signature.
    assert not freshness_checks(stale, [0.26, 0.29, 0.8], cold, 0.92, 0.93)["pass"]
    # Between the two: still fails if nearer the stale side.
    assert not freshness_checks(stale, [0.19, 0.19, 0.19], cold, 0.92, 0.93)["closer_to_cold"]
    # A stale draft pass keeps samples exact but lowers acceptance.
    hidden = freshness_checks(stale, [0.04, 0.07, 0.5], cold, 0.80, 0.93)
    assert hidden["closer_to_cold"] and not hidden["acceptance_ok"] and not hidden["pass"]
    # If the perturbation barely separates stale from cold, the test proves nothing.
    weak = freshness_checks([0.07, 0.08, 0.09], [0.05, 0.06, 0.07], [0.05, 0.06, 0.07], None, None)
    assert not weak["conclusive"] and not weak["pass"] and weak["acceptance_ok"]


def test_graph_sync_compares_each_path_with_the_same_path_on_a_cold_engine():
    old, new, noisy = [-1.0, -2.0, -3.0], [-1.2, -1.7, -3.4], [-1.21, -1.75, -3.3]
    probe = lambda graph, eager: {4: {"graph": graph, "eager": eager}}  # noqa: E731
    fresh = graph_sync_checks(probe(old, old), probe(noisy, new), probe(noisy, new), {4: new})
    assert fresh["pass"]  # graph and eager may differ numerically; each matches its cold twin
    assert fresh["worst"]["graph_vs_eager"] == pytest.approx(0.16 / 3)
    assert fresh["numerics"]["eager_vs_fp32"] == 0 and not fresh["numerics"]["graph_no_worse_than_eager"]
    stale = graph_sync_checks(probe(old, old), probe(old, new), probe(new, new))
    assert not stale["pass"] and stale["worst"]["graph_vs_cold_graph"] == pytest.approx(0.3)
    assert stale["per_length"]["4"]["graph_change"] == 0 and "numerics" not in stale
    # A stale eager path, or an update too small to see, also fails.
    assert not graph_sync_checks(probe(old, old), probe(new, old), probe(new, new))["pass"]
    assert not graph_sync_checks(probe(old, old), probe(old, old), probe(old, old))["pass"]
    with pytest.raises(ValueError):
        mean_abs_gap([1.0], [1.0, 2.0])


def test_scale_check_needs_real_parking_and_matching_scores():
    def cell(nll, offload, acceptance=0.70):
        return {"nll": {"nll_per_token": nll, "per_sequence": [nll, nll + 0.1]}, "acceptance": acceptance,
                "admission": {"offload_pages": offload, "restore_pages": offload, "spec_restores": 3 if offload else 0},
                "reward_mean": 0.75, "tokens": 800, "n": 128}

    assert scale_checks(cell(0.180, 0), cell(0.185, 5000))["pass"]
    assert not scale_checks(cell(0.180, 0), cell(0.185, 0))["pass"]  # the tight pool never parked: nothing tested
    assert not scale_checks(cell(0.180, 10), cell(0.185, 5000))["pass"]  # the control parked too
    assert not scale_checks(cell(0.180, 0), cell(0.230, 5000))["pass"]  # corrupted KV raises NLL
    assert not scale_checks(cell(0.180, 0), cell(0.185, 5000, acceptance=0.60))["pass"]


def test_temperature_check_needs_sharper_samples_at_lower_temperature():
    def cell(nll, prefix, acceptance=0.7):
        return {"nll": {"nll_per_token": nll}, "common_prefix": prefix, "acceptance": acceptance}

    good = temperature_checks({1.0: cell(0.20, 20), 0.65: cell(0.12, 30), 0.3: cell(0.05, 60)})
    assert good["pass"] and good["temperatures"] == [1.0, 0.65, 0.3] and good["acceptance"] == [0.7, 0.7, 0.7]
    ignored = temperature_checks({1.0: cell(0.20, 20), 0.65: cell(0.20, 21), 0.3: cell(0.19, 22)})
    assert not ignored["nll_decreases"] and ignored["prefix_increases"] and not ignored["pass"]
    assert mean_common_prefix([[1, 2, 3], [1, 2, 4], [5, 6], [5, 6]], 2) == 2.0
