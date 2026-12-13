import numpy as np

from analysis.rq1_kv_share import fit_step_time, kv_tokens


def test_kv_tokens_frees_finished_sequences():
    # two sequences of lengths 1 and 3, prompt 10 tokens each, one token per active sequence per step
    active = np.array([2, 1, 1])
    emitted = np.array([2, 1, 1])
    # step 0: both hold 10+1; step 1: short one finished, long holds 10+2; step 2: 10+3
    assert kv_tokens([3, 1], active, emitted, prompt_tokens=10).tolist() == [22, 12, 13]


def test_fit_recovers_fixed_and_per_token_cost():
    rng = np.random.default_rng(0)
    kv = rng.uniform(1e4, 5e5, 2000)
    dt = 2e-3 + 35e-9 * kv
    fit = fit_step_time(dt, kv)
    assert abs(fit["fixed_ms"] - 2.0) < 1e-6 and abs(fit["ns_per_kv_token"] - 35.0) < 1e-6
    assert 0 < fit["attention_share"] < 1 and fit["r2"] > 0.999
