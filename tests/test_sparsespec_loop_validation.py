"""The integration probe must not accidentally start the research training arm."""

from ssgrpo import config as C
from ssgrpo.engine.sparsespec_loop_validation import sync_config
from ssgrpo.results import checkpoint


def test_sync_probe_uses_real_loop_without_rollout_training_or_weight_exports():
    cfg = sync_config("probe", "/tmp/probe", "test-sha")
    assert cfg.train.steps == 0 and cfg.train.resume_every == 0 and cfg.train.export_steps == ()
    assert cfg.sync_test and not cfg.use_wandb
    assert cfg.gpu_pin == "H100!:2"
    assert cfg.engine_kwargs["weight_sync"] == "inplace"
    assert {key: cfg.engine_kwargs[key] for key in checkpoint(0)} == checkpoint(0)
    assert cfg.engine_factory == "ssgrpo.engine.sparsespec_engine:SparseSpecEngine"
    assert cfg.train.lr == C.TrainConfig().lr


def test_cold_engine_options_are_independent_of_running_engine_options():
    cfg = sync_config("probe", "/tmp/probe", "test-sha")
    cfg.engine_kwargs["kv_capacity"] = 1
    assert cfg.sync_test_cold_kwargs["kv_capacity"] != 1
