"""Pure-Python parts of ssgrpo/grpo_loop.py (no GPU, no torch)."""

import json

from ssgrpo.engine.interface import EngineStepLog, Rollout, RolloutResult
from ssgrpo.grpo_loop import LoopConfig, rollout_metrics, truncate_metrics


def test_truncate_metrics(tmp_path):
    p = tmp_path / "metrics.jsonl"
    assert truncate_metrics(p, 3) == 0  # missing file is fine
    p.write_text("".join(json.dumps({"step": s, "x": s * 1.5}) + "\n" for s in range(1, 7)))
    assert truncate_metrics(p, 4) == 2
    assert [json.loads(ln)["step"] for ln in p.read_text().splitlines()] == [1, 2, 3, 4]
    assert truncate_metrics(p, 4) == 0
    assert truncate_metrics(p, 0) == 4 and p.read_text() == ""


def test_rollout_metrics():
    rollouts = [Rollout([1] * 10, "stop"), Rollout([1] * 30, "length"), Rollout([1] * 20, "stop"), Rollout([1] * 40, "stop")]
    logs = [EngineStepLog(t=1.0 + i, active_seqs=a, tokens_emitted=a) for i, a in enumerate([4, 4, 4, 2, 1, 1])]
    res = RolloutResult(rollouts=rollouts, step_logs=logs, t_start=0.0, t_end=6.0)
    m = rollout_metrics(res, total_seqs=4)
    assert m["len/mean"] == 25 and m["len/max"] == 40 and m["len/truncation_rate"] == 0.25
    # tail = active < 0.25 * 4 = 1 -> no step qualifies; everything is full-batch
    assert m["time/rollout_full_batch_s"] == 6.0 and m["rollout/tail_steps"] == 0
    assert m["rollout/decode_steps"] == 6 and abs(m["rollout/tokens_per_s"] - 100 / 6) < 1e-9


def test_loop_config_defaults_match_baseline():
    cfg = LoopConfig(run="x", run_dir="/tmp/x")
    assert cfg.engine_factory == "ssgrpo.engine.vllm_engine:VLLMEngine"
    assert cfg.engine_kwargs == {"max_num_seqs": 128}
    assert cfg.sync_test_cold_kwargs == {"gpu_memory_utilization": 0.30, "max_num_seqs": 128}
    cfg.sync_test_cold_kwargs["x"] = 1  # defaults are per-instance copies
    assert "x" not in LoopConfig(run="y", run_dir="/tmp/y").sync_test_cold_kwargs
