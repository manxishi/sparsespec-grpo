import copy
import gzip
import json

import pytest

from analysis.rq2_acceptance import (acceptance_by_phase, acceptance_by_position, block_acceptance, load_runs,
                                     phase_total, training_arm, training_batches, trend)
from ssgrpo import results as R
from ssgrpo.engine.interface import EngineStepLog


def test_acceptance_is_proposal_weighted_and_phase_boundary_is_strict():
    logs = [EngineStepLog(1, 8, 5, 1, 1), EngineStepLog(3, 2, 3, 0, 9),
            EngineStepLog(4, 1, 4, 2, 4)]
    out = acceptance_by_phase(logs, 0, 8)
    assert out["full"] == {"accepted": 1, "drafted": 10, "acceptance": 0.1, "seconds": 3}
    assert out["tail"]["acceptance"] == 0.5
    assert out["all"]["acceptance"] == 3 / 14
    assert out["all"]["seconds"] == 4


def test_no_proposals_is_undefined_instead_of_zero_acceptance():
    out = acceptance_by_phase([EngineStepLog(1, 8, 1, 0, 0)], 0, 8)
    assert out["all"]["acceptance"] is None
    assert out["tail"]["acceptance"] is None


def test_vllm_or_invalid_counts_cannot_be_treated_as_sparse_acceptance():
    for row in (EngineStepLog(1, 8, 1), EngineStepLog(1, 8, 1, 2, 1)):
        with pytest.raises(ValueError, match="acceptance counts"):
            acceptance_by_phase([row], 0, 8)


@pytest.fixture
def harness_run(tmp_path, monkeypatch):
    monkeypatch.setattr(R, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(R, "load_drift_summary", lambda: {"summary": {
        "0": {"kl_per_token": 0}, "50": {"kl_per_token": 0.001}}})
    folder = tmp_path / "rq2-test"
    (folder / "engine_logs").mkdir(parents=True)
    engine = {"engine": "sparsespec-test1", "kv_cache": "sparse", "draft_length": 8,
        "kv_capacity": 8192, "budget_ratio": 0.05, "num_min_budget": 128,
        "max_num_seqs": 8, "chunk_size": 256, "max_model_len": 17408,
        "cuda_graphs": False, "async_cpu": False, "prefix_caching": False, "seed": 0,
        "reserve": "none", "admission_policy": "bounded-lifo-v2"}
    labels = {}
    for step in (0, 50):
        label = f"step{step:03d}"
        labels[label] = {"status": "done", "checkpoint": R.checkpoint(step),
            "engine_meta": {**engine, **R.checkpoint(step)}, "prompts_sha": "same-prompts",
            "spec": {"ckpt": step, "n": 4, "max_tokens": 256, "temperature": 1.0, "seed": 0},
            "summary": {"n_samples": 8, "n_prompts": 2}}
        with gzip.open(folder / "engine_logs" / f"{label}.jsonl.gz", "wt") as fh:
            for i in range(40):
                row = {"engine": engine["engine"], "run": "rq2-test", "step": step, "t_start": 0, "t": i + 1,
                       "active_seqs": 8, "tokens_emitted": 3, "tokens_accepted": 2, "tokens_drafted": 4}
                fh.write(json.dumps(row) + "\n")
    meta = {"factory": "ssgrpo.engine.sparsespec_engine:SparseSpecEngine", "labels": labels}

    def write(changed=None):
        (folder / "meta.json").write_text(json.dumps(meta if changed is None else changed))

    write()
    return meta, write


def test_loader_links_matched_cells_to_baseline_drift(harness_run):
    points = load_runs(["rq2-test"])
    assert [p["policy_drift_kl_per_token"] for p in points] == [0, 0.001]
    assert all(p["phases"]["all"]["acceptance"] == 0.5 for p in points)


@pytest.mark.parametrize("change,match", [
    (lambda e: e["engine_meta"].update(budget_ratio=0.1), "fixed effective"),
    (lambda e: e["checkpoint"].update(revision="step-100"), "Checkpoint provenance"),
    (lambda e: e.update(prompts_sha="other-prompts"), "share exact prompts"),
    (lambda e: e["summary"].update(n_samples=9), "Sample count"),
])
def test_loader_rejects_confounded_or_mislabeled_cells(harness_run, change, match):
    meta, write = harness_run
    changed = copy.deepcopy(meta)
    change(changed["labels"]["step050"])
    write(changed)
    with pytest.raises(ValueError, match=match):
        load_runs(["rq2-test"])


def test_block_spread_is_proposal_weighted_per_block():
    logs = [EngineStepLog(i, 8, 1, 1 if i < 10 else 3, 4) for i in range(20)]
    out = block_acceptance(logs, blocks=4)
    assert out["blocks"] == 4 and out["min"] == 0.25 and out["max"] == 0.75 and out["mean"] == 0.5
    assert out["se"] == pytest.approx((4 * 0.0625 / 3 / 4) ** 0.5)
    with pytest.raises(ValueError):
        block_acceptance(logs[:3], blocks=4)


def test_phases_use_engine_slots_when_requests_outnumber_them():
    assert phase_total(1600, 128) == 128 and phase_total(64, 128) == 64
    # 1,600 queued requests with 128 slots: the batch is full until fewer than 32 remain.
    logs = [EngineStepLog(1, 128, 9, 6, 8), EngineStepLog(2, 40, 9, 6, 8), EngineStepLog(3, 31, 9, 2, 8)]
    out = acceptance_by_phase(logs, 0, 128)
    assert out["full"]["drafted"] == 16 and out["tail"] == {"accepted": 2, "drafted": 8, "acceptance": 0.25, "seconds": 1}


def test_position_curve_follows_survivors_and_stops_when_slots_turn_over():
    row = lambda unfinished, emitted, accepted: {"active_seqs": unfinished, "tokens_emitted": emitted,  # noqa: E731
                                                  "tokens_accepted": accepted, "tokens_drafted": 20000}
    # One batch of 4 sequences: 40 tokens each per row, then two finish and the survivors continue.
    batch = [row(4, 160, 19000), row(4, 160, 18000), row(2, 80, 15000), row(2, 80, 15000)]
    curve = acceptance_by_position(batch, 4, 4)
    assert [(b["from"], b["to"]) for b in curve] == [(0, 80), (80, 180)]
    assert curve[0]["acceptance"] == 19000 / 20000 and curve[1]["drafted"] == 60000
    # Rolling set: 40 requests, 4 slots. Rows after more than 10% of the slots turned over are dropped.
    rolling = [row(40, 160, 19000), row(40, 160, 18000), row(39, 160, 1), row(39, 160, 1)]
    curve = acceptance_by_position(rolling, 40, 4)
    assert sum(b["drafted"] for b in curve) == 40000 and curve[-1]["acceptance"] == 18000 / 20000
    with pytest.raises(ValueError):
        acceptance_by_position(batch, 2, 4)


def test_trend_reports_rank_correlation_and_thirds():
    rising = trend([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
    assert rising["spearman_rho_vs_step"] == pytest.approx(1.0)
    assert rising["thirds"] == pytest.approx([0.15, 0.4, 0.65])  # middle third takes the remainder
    assert (rising["n"], rising["min"], rising["max"]) == (7, 0.1, 0.7)
    assert rising["linear_change_over_run"] == pytest.approx(0.6)
    assert rising["mean_abs_step_change"] == pytest.approx(0.1)
    falling = trend([6, 5, 4, 3, 2, 1])
    assert falling["spearman_rho_vs_step"] == pytest.approx(-1.0)
    assert falling["mean"] == pytest.approx(3.5)
    for bad in ([0.7] * 5, [0.7] * 5 + [float("nan")], [0.7] * 9):  # too few, not finite, constant
        with pytest.raises(ValueError):
            trend(bad)


def test_trend_uses_ranks_not_values():
    doubling = trend([1, 2, 4, 8, 16, 32, 64])  # monotone but far from linear
    assert doubling["spearman_rho_vs_step"] == pytest.approx(1.0)
    assert doubling["spearman_p"] < 0.001
    # ranks 1,3,2,5,4,6 against 1..6: sum d^2 = 4, rho = 1 - 6*4/(6*35)
    assert trend([10, 30, 20, 50, 40, 60])["spearman_rho_vs_step"] == pytest.approx(1 - 24 / 210)
    lo, hi = trend([1.0, 1.2, 0.9, 1.1, 1.0, 1.15, 0.95, 1.05])["linear_change_ci95"]
    assert lo < 0 < hi  # noise around a level: the interval for the change spans zero


def test_training_arm_on_the_committed_run_is_consistent():
    arm = training_arm(batches=training_batches())
    steps = arm["per_step"]
    assert [p["step"] for p in steps] == list(range(1, 31)) and arm["n"] == 30
    assert arm["min"] <= arm["pooled_acceptance"] <= arm["max"]
    assert arm["mean"] == pytest.approx(sum(p["acceptance"] for p in steps) / 30)
    assert {q["step"] for q in arm["same_prompts_as_rq1"]} == {1, 26}
    assert all(t["n_steps"] >= 6 and -1 <= t["spearman_rho_vs_step"] <= 1 for t in arm["position_trend"])
