"""The committed baseline data is complete and consistent with the logged metrics."""

import pytest

from ssgrpo import config as C
from ssgrpo import results as R
from ssgrpo.engine.interface import phase_split

RUN = R.BASELINE_RUN


def test_baseline_files_complete():
    assert R.engine_log_steps(RUN) == list(range(1, 101))
    assert [m["step"] for m in R.load_metrics(RUN)] == list(range(1, 101))
    assert sorted(R.load_evals(RUN)) == list(R.BASELINE_STEPS)
    assert R.load_drift_summary()["summary"]


@pytest.mark.parametrize("step", [1, 50, 100])
def test_engine_log_reproduces_logged_phase_split(step):
    logs, t_start = R.load_engine_log(RUN, step)
    m = R.load_metrics(RUN)[step - 1]
    ps = phase_split(logs, t_start, C.ROLLOUTS_PER_STEP, C.TAIL_ACTIVE_FRACTION)
    assert len(logs) == m["rollout/decode_steps"]
    assert ps["tail_steps"] == m["rollout/tail_steps"]
    assert ps["full_s"] == pytest.approx(m["time/rollout_full_batch_s"], abs=1e-3)
    assert ps["tail_s"] == pytest.approx(m["time/rollout_tail_s"], abs=1e-3)
    assert sum(lg.tokens_emitted for lg in logs) == pytest.approx(m["len/mean"] * C.ROLLOUTS_PER_STEP)


def test_checkpoint_kwargs():
    assert R.checkpoint(50) == {"model": R.BASELINE_HF_REPO, "revision": "step-050"}
