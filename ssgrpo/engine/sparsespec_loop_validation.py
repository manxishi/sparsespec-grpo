"""B's bounded integration of the team's unchanged GRPO weight-sync test."""

from __future__ import annotations

import json
import time
import traceback
from pathlib import Path

from ssgrpo.config import TrainConfig
from ssgrpo.engine.sparsespec_validation import FACTORY, SMOKE_KWARGS
from ssgrpo.grpo_loop import LoopConfig
from ssgrpo.results import checkpoint


def sync_config(run: str, run_dir: str, git_sha: str) -> LoopConfig:
    """No rollout training steps, exports or resume state; only the sync probe."""
    return LoopConfig(
        run=run, run_dir=run_dir, git_sha=git_sha,
        train=TrainConfig(steps=0, resume_every=0, export_steps=()),
        engine_factory=FACTORY,
        engine_kwargs={**checkpoint(0), **SMOKE_KWARGS, "weight_sync": "inplace"},
        sync_test=True, sync_test_cold_kwargs=dict(SMOKE_KWARGS),
        use_wandb=False, env_modules=("torch",), reward_workers=1,
    )


def validate_loop(out_dir: str, git_sha: str, image_id: str, commit) -> dict:
    from ssgrpo.grpo_loop import run_grpo

    root = Path(out_dir)
    if root.exists():
        raise FileExistsError(f"Refusing to overwrite {root}")
    root.mkdir(parents=True)
    cfg = sync_config(root.name, str(root), git_sha)
    report = {"status": "running", "kind": "GRPO-loop-weight-sync", "git_sha": git_sha,
              "base_image": image_id, "started": time.time(), "checkpoint": checkpoint(0),
              "gpu_requested": cfg.gpu_pin, "seed": cfg.train.seed,
              "engine_factory": cfg.engine_factory, "engine_kwargs": cfg.engine_kwargs,
              "train": cfg.train.to_dict(), "sampling": "No rollout samples",
              "probe": "Unchanged weight_sync_test: one artificial large update; zero GRPO rollout steps"}

    def save():
        (root / "meta.json").write_text(json.dumps(report, indent=2))
        commit()

    save()
    try:
        # run_grpo must create GPU-0's worker before the parent initializes CUDA
        # on GPU 1. Do not query torch.cuda in this wrapper before this call.
        result = run_grpo(cfg, commit=commit)
        report["loop_result"] = result
        report["sync_test"] = json.loads((root / "sync_test.json").read_text())
        save()
        if result["steps"] != 0 or not report["sync_test"]["primary_pass"]:
            raise RuntimeError("GRPO-loop sync test failed the shared primary criterion")
        report["status"] = "passed"
        report["interpretation"] = "Shared weight-sync test only; no training-timing or sampling-equivalence claim."
        return report
    except Exception:
        report["status"], report["error"] = "failed", traceback.format_exc()
        raise
    finally:
        report["finished"] = time.time()
        save()
