"""Unit tests for advantages and the full-batch/tail split."""

import pytest

from ssgrpo.engine.interface import EngineStepLog, phase_split


def test_group_advantages():
    pytest.importorskip("torch")
    from ssgrpo.trainer import group_advantages

    adv, frac_equal = group_advantages([1, 0, 0, 0, 0, 0, 0, 1] + [1] * 8, 8)
    assert frac_equal == 0.5
    assert adv[8:] == [0.0] * 8
    assert abs(sum(adv[:8])) < 1e-9 and adv[0] > 0 > adv[1]


def test_phase_split():
    logs = [EngineStepLog(t=1.0 + i * 0.01, active_seqs=a, tokens_emitted=a) for i, a in enumerate([128] * 10 + [20] * 5)]
    ps = phase_split(logs, 0.9, 128, 0.25)
    assert ps["full_steps"] == 10 and ps["tail_steps"] == 5
    assert ps["tail_tokens"] == 100
    assert abs(ps["full_s"] - 0.19) < 1e-9 and abs(ps["tail_s"] - 0.05) < 1e-9
