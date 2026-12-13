import copy

import pytest

from ssgrpo import config as C
from ssgrpo.engine.sparsespec_sanity import acceptance_report, sanity_job, validate_samples


def test_sanity_uses_full_shared_settings_and_first_training_batch():
    job = sanity_job("test")
    assert job.prompts == "train_step:1" and job.ckpt == job.seed == 0
    assert job.n == C.SAMPLES_PER_PROMPT
    assert job.max_tokens == C.MAX_RESPONSE_TOKENS
    assert job.temperature == C.ROLLOUT_TEMPERATURE
    assert job.engine_kwargs["max_num_seqs"] == C.ROLLOUTS_PER_STEP
    assert job.save_resp_ids and job.log_step == 1


def test_capacity_override_changes_only_cache_capacity():
    default = sanity_job("test")
    candidate = sanity_job("test", kv_capacity=245760)
    assert candidate.engine_kwargs == {"max_num_seqs": C.ROLLOUTS_PER_STEP, "kv_capacity": 245760}
    assert default.engine_kwargs == {"max_num_seqs": C.ROLLOUTS_PER_STEP}
    assert candidate.__dict__ == {**default.__dict__, "engine_kwargs": candidate.engine_kwargs}


def fixture_samples():
    return [{"id": "a", "sample_idx": 0, "resp_ids": [1, 9], "n_tokens": 2, "finish_reason": "stop", "reward": 1.0},
            {"id": "a", "sample_idx": 1, "resp_ids": [1, 2, 3], "n_tokens": 3, "finish_reason": "length", "reward": 0.0}]


def test_both_eos_at_cap_and_length_without_eos_are_valid():
    samples = fixture_samples()
    samples[0]["resp_ids"] = [1, 2, 9]
    samples[0]["n_tokens"] = 3
    result = validate_samples(samples, [{"id": "a"}], {8, 9}, n=2, max_tokens=3)
    assert result == {"n_samples": 2, "tokens_total": 6, "stop_count": 1, "length_count": 1}


@pytest.mark.parametrize("changes", [
    {"id": "b"}, {"sample_idx": 1}, {"n_tokens": 1}, {"resp_ids": [9, 1]},
    {"resp_ids": [1, 2]}, {"resp_ids": []}, {"resp_ids": [-1, 9]},
    {"finish_reason": "length"}, {"finish_reason": "other"}, {"reward": 0.5},
])
def test_bad_samples_fail_closed(changes):
    samples = copy.deepcopy(fixture_samples())
    samples[0].update(changes)
    with pytest.raises(ValueError):
        validate_samples(samples, [{"id": "a"}], {8, 9}, n=2, max_tokens=3)


def test_missing_response_is_rejected():
    with pytest.raises(ValueError, match="count"):
        validate_samples(fixture_samples()[:1], [{"id": "a"}], {8, 9}, n=2, max_tokens=3)


def test_cache_mode_override_changes_only_cache_mode():
    default = sanity_job("test")
    control = sanity_job("test", kv_cache="full")
    assert control.engine_kwargs == {"max_num_seqs": C.ROLLOUTS_PER_STEP, "kv_cache": "full"}
    assert control.__dict__ == {**default.__dict__, "engine_kwargs": control.engine_kwargs}


def test_acceptance_is_required_for_speculation_and_forbidden_for_the_full_control():
    spec_logs = [{"tokens_drafted": 8, "tokens_accepted": 6}, {"tokens_drafted": 8, "tokens_accepted": 5}]
    plain_logs = [{"tokens_drafted": 0, "tokens_accepted": 0}, {"tokens_emitted": 3}]
    assert acceptance_report(spec_logs, None) == {"drafted": 16, "accepted": 11, "ratio": 11 / 16}
    assert acceptance_report(plain_logs, "full") == {"drafted": 0, "accepted": 0, "ratio": None}
    with pytest.raises(RuntimeError, match="Missing"):
        acceptance_report(plain_logs, "sparse")
    with pytest.raises(RuntimeError, match="unexpectedly"):
        acceptance_report(spec_logs, "full")
