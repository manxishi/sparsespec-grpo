"""The EAGLE-3 analysis on the committed runs: internal consistency, not the values themselves."""

import pytest

pytest.importorskip("matplotlib")
from analysis import rq2_eagle3 as E  # noqa: E402
from ssgrpo import results as R  # noqa: E402

pytestmark = pytest.mark.skipif(not (R.run_dir(E.ACCEPTANCE_RUN) / "meta.json").exists(), reason="EAGLE-3 runs not present")


def test_acceptance_sets_cover_the_three_checkpoints_and_are_self_consistent():
    sets = E.acceptance_sets()
    assert [p["checkpoint"] for p in sets] == [0, 50, 100] and all(p["n_samples"] == 400 for p in sets)
    for p in sets:
        assert 0 < p["accepted"] < p["drafted"] == 2 * p["verifications"]
        first, second = p["acceptance_by_draft_position"]
        assert first > second and abs((first + second) / 2 - p["acceptance"]) < 1e-12
        assert abs(p["tokens_per_verification"] - (1 + 2 * p["acceptance"])) < 1e-12
        # every token is emitted either at a response's first sampling step or by a verification
        assert abs(p["drafted_minus_expected"]) <= 2 * 3 * p["n_samples"]
        assert sum(b["drafted"] for b in p["by_position"]) <= p["drafted"]


def test_training_batches_use_the_same_reference_as_the_rq1_analysis_and_the_control_reproduces_it():
    tb = E.training_batches()
    assert set(tb["per_step"]) == {"vLLM in-loop", "SparseSpec", "EAGLE-3"}
    for arm in ("SparseSpec", "EAGLE-3"):
        ratios = [tb["per_step"][arm][str(s)]["vs_inloop"]["tok_s"] for s in E.STEPS]
        assert abs(sum(ratios) / 4 - tb["mean_vs_inloop"][arm]["tok_s"]) < 1e-12
        for s in E.STEPS:
            row, ref = tb["per_step"][arm][str(s)], tb["per_step"]["vLLM in-loop"][str(s)]
            assert abs(row["vs_inloop"]["tok_s"] - (row["tokens"] / row["wall_s"]) / (ref["tokens"] / ref["wall_s"])) < 1e-9
    assert tb["control"]["same_samples"] and 0.9 < tb["control"]["tok_s_ratio_to_rq1_vllm"] < 1.1
    assert tb["repeat"]["same_prompts"] and tb["repeat"]["same_samples"]


def test_sweep_row_is_the_16k_cap_and_ratios_are_against_the_committed_vllm_sweep():
    sw = E.sweep()
    assert list(sw) == ["bs32-cap16k", "bs64-cap16k", "bs128-cap16k", "bs256-cap16k"]
    for c in sw.values():
        assert abs(c["eagle3_tokps_ratio"] - c["eagle3_tok_s"] / c["vllm_tok_s"]) < 1e-12
        assert abs(c["sparsespec_tokps_ratio"] - c["sparsespec_tok_s"] / c["vllm_tok_s"]) < 1e-12


def test_sample_check_pairs_all_200_prompts_at_each_checkpoint():
    sc = E.sample_check()
    assert set(sc) == {"step000", "step050", "step100"}
    assert all(r[m]["n"] == 200 for r in sc.values() for m in ("accuracy", "mean_len", "truncation", "nll_per_token", "nll_per_token_matched"))


def test_matched_nll_is_zero_mean_when_both_sides_are_the_same_distribution():
    """Two samples drawn from eight, against the other pairs of the same eight: no sample-count bias."""
    import random

    rng = random.Random(0)
    rows = lambda pid, k: [{"id": pid, "logprob_sum": -n * rng.uniform(0.1, 0.4), "n_tokens": n} for n in (rng.randint(50, 5000) for _ in range(k))]  # noqa: E731
    a = {"scores": [r for pid in range(400) for r in rows(pid, 8)]}
    b = {"scores": [r for pid in range(400) for r in rows(pid, 2)]}
    r = E.matched_nll(a, b)
    assert r["n"] == 400 and r["ci"][0] < 0 < r["ci"][1] and not r["interval_excludes_zero"]
    with pytest.raises(ValueError):
        E.matched_nll(a, {"scores": b["scores"][2:]})


def test_planned_8_sample_check_has_every_measure_against_both_references():
    if not (R.run_dir(E.CHECK_RUN) / "meta.json").exists():
        pytest.skip("8-sample check not run yet")
    res = E.sample_check_8()
    assert set(res["against"]) == set(E.CHECK_REFERENCES)
    for r in res["against"].values():
        assert set(r) == {"accuracy", "mean_len", "truncation", "nll_per_token", "nll_per_token_engine"}
        assert all(v["n"] == 200 and v["ci95"][0] < v["ci"][0] <= v["ci"][1] < v["ci95"][1] for v in r.values())
