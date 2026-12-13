import pytest

from ssgrpo import config as C
from ssgrpo.engine.sparsespec_engine import trim_response
from ssgrpo.engine.sparsespec_upstream_reference import ARMS, UPSTREAM_KWARGS, arm_kwargs, summarize_arm, summarize_rows


def test_arms_share_study_settings_and_differ_only_in_mode_flags():
    assert ARMS[0] == {"label": "pillar-graph-async", "kv_cache": "pillar", "cuda_graph": True, "async_cpu": True}
    assert len({arm["label"] for arm in ARMS}) == len(ARMS)
    assert ARMS[-1]["label"] == "pillar-eager-sync"  # the arm most likely to hit the limit runs last
    for arm in ARMS:
        kwargs = arm_kwargs(arm)
        assert {k: kwargs[k] for k in UPSTREAM_KWARGS} == UPSTREAM_KWARGS
        assert set(kwargs) - set(UPSTREAM_KWARGS) == {"kv_cache", "cuda_graph", "async_cpu"}
    assert UPSTREAM_KWARGS["model_name"] == C.MODEL_ID
    assert UPSTREAM_KWARGS["temperature"] == C.ROLLOUT_TEMPERATURE
    assert UPSTREAM_KWARGS["max_batch_size"] == C.ROLLOUTS_PER_STEP
    assert UPSTREAM_KWARGS["clip_length"] == C.MAX_PROMPT_TOKENS + C.MAX_RESPONSE_TOKENS
    assert UPSTREAM_KWARGS["admit_policy"] == "offloading"  # "naive" is deprecated upstream


def test_summary_reports_raw_and_study_rule_throughput():
    eos = {9}
    raw = [[1, 2, 9, 4], [1, 2, 3], [5, 6]]  # overshoot past EOS, capped, EOS stripped by upstream
    trimmed = [trim_response(ids, 3, eos) for ids in raw]
    summary = summarize_arm([len(ids) for ids in raw], [(len(ids), reason) for ids, reason in trimmed],
                            [1.0, 0.0, 1.0], 2.0)
    assert summary["tokens_raw"] == 9 and summary["tokens_per_s_raw"] == 4.5
    assert summary["tokens_trimmed"] == 8 and summary["tokens_per_s_trimmed"] == 4.0
    assert (summary["stop_count"], summary["length_count"], summary["eos_stripped_count"]) == (1, 1, 1)
    assert summary["overshoot_tokens"] == 1
    assert summary["reward_mean"] == pytest.approx(2 / 3)


@pytest.mark.parametrize("raw,trimmed,rewards,seconds", [
    ([], [], [], 1.0), ([3], [(3, "stop")], [1.0], 0.0), ([3], [(4, "stop")], [1.0], 1.0),
    ([3, 3], [(3, "stop")], [1.0], 1.0), ([3], [(3, "stop")], [], 1.0),
])
def test_inconsistent_arm_outputs_fail(raw, trimmed, rewards, seconds):
    with pytest.raises(ValueError):
        summarize_arm(raw, trimmed, rewards, seconds)


def test_iteration_summary_weights_residency_by_time_and_counts_acceptance():
    rows = [[10.0, 4, 0, 0, 0, 0], [10.5, 10, 1, 30, 6, 8], [12.0, 30, 3, 50, 5, 8]]
    summary = summarize_rows(rows)
    assert summary["iterations"] == 3 and summary["logged_s"] == 2.0
    assert summary["mean_iteration_ms"] == 1000.0
    assert summary["max_iteration_s"] == 1.5
    assert summary["resident_time_mean"] == pytest.approx((10 * 0.5 + 30 * 1.5) / 2.0)
    assert (summary["resident_max"], summary["parked_max"]) == (30, 3)
    assert summary["acceptance"] == 11 / 16
    assert summarize_rows(rows[:1]) == {"iterations": 1}
