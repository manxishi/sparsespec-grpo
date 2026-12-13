"""B's research presets must be C's vLLM presets with only the engine swapped."""

from dataclasses import asdict

import pytest

from ssgrpo import config as C
from ssgrpo.engine import sparsespec_research as R

bench = pytest.importorskip("modal_app.bench")


def strip(job, drop_kwargs=("kv_cache",)):
    d = asdict(job)
    d["engine_kwargs"] = {k: v for k, v in d["engine_kwargs"].items() if k not in drop_kwargs}
    return {k: v for k, v in d.items() if k != "run"}


def test_rq1_presets_match_vllm_except_run_name_and_cache_mode():
    vllm = bench.presets()
    assert [strip(j) for j in R.rq1_sweep()] == [strip(j) for j in vllm["rq1-sweep"][1]]
    assert [strip(j) for j in R.rq1_sweep("full")] == [strip(j) for j in vllm["rq1-sweep"][1]]
    assert strip(R.rq1_rerun()[0]) == strip(vllm["rq1-rerun"][1][0])
    assert {j.run for j in R.rq1_sweep()} == {"rq1-sweep-sparsespec"}
    assert {j.run for j in R.rq1_rerun()} == {"rq1-sparsespec"}
    assert {j.run for j in R.rq1_sweep("full")} == {"rq1-sweep-sparsespec-full"}
    assert all(j.engine_kwargs["kv_cache"] == "full" for j in R.rq1_sweep("full") + R.rq1_rerun("full"))
    assert all("kv_cache" not in j.engine_kwargs for j in R.rq1_sweep() + R.rq1_rerun())


def test_training_configuration_batches_pair_with_the_checkpoint_before_each_step():
    jobs = R.rq1_rerun()
    assert [(j.label, j.ckpt, j.prompts, j.log_step) for j in jobs] == [
        ("train-step1", 0, "train_step:1", 1), ("train-step26", 25, "train_step:26", 26),
        ("train-step51", 50, "train_step:51", 51), ("train-step76", 75, "train_step:76", 76)]
    assert all(j.max_tokens == C.MAX_RESPONSE_TOKENS and j.temperature == C.ROLLOUT_TEMPERATURE for j in jobs)


def test_rq4_matches_vllm_except_concurrency_and_keeps_response_ids():
    ours, theirs = R.rq4(), bench.presets()["rq4"][1]
    assert [strip(j, ("max_num_seqs",)) for j in ours] == [strip(j, ("max_num_seqs",)) for j in theirs]
    assert {j.run for j in ours} == {"rq4-sparsespec-seed0"} and all(j.save_resp_ids for j in ours)
    assert all(j.engine_kwargs == {"max_num_seqs": C.ROLLOUTS_PER_STEP} for j in ours)


def test_rq2_changes_only_temperature_and_run_name():
    cold, base = R.rq2_t065(), R.rq4()
    assert [j.temperature for j in cold] == [0.65] * 3
    assert [{**strip(j), "temperature": C.ROLLOUT_TEMPERATURE} for j in cold] == [strip(j) for j in base]
    assert {j.run for j in cold} == {"rq2-sparsespec-t065-seed0"}


def test_every_preset_has_unique_run_label_pairs_and_known_modes():
    for name, jobs in R.presets().items():
        pairs = [(j.run, j.label) for j in jobs]
        assert jobs and len(set(pairs)) == len(pairs), name
    with pytest.raises(ValueError):
        R.rq4("dense")
