"""Loaders for run outputs committed under results/<run>/ (see results/README.md).

The team has no shared Modal workspace, so every output another person needs is
committed to the repo (small files) or published on the Hugging Face Hub
(checkpoints). Read them through these helpers so paths and formats stay in one place.

    from ssgrpo import results as R
    logs, t_start = R.load_engine_log(R.BASELINE_RUN, step=1)
    metrics = R.load_metrics(R.BASELINE_RUN)          # one dict per GRPO step
    VLLMEngine(**R.checkpoint(50))                    # model + revision on the HF Hub
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

from ssgrpo.engine.interface import EngineStepLog

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

BASELINE_RUN = "baseline-vllm-seed0"
BASELINE_STEPS = (0, 25, 50, 75, 100)
# Public HF Hub repo holding the baseline exports: branch "step-XXX" per checkpoint, main = step 100.
# step-000 is byte-identical to Qwen/Qwen3-1.7B (minus the tied lm_head copy).
BASELINE_HF_REPO = "christykl/sparsespec-grpo-baseline"

_LOG_FIELDS = ("t", "active_seqs", "tokens_emitted", "tokens_accepted", "tokens_drafted", "per_seq")


def checkpoint(step: int) -> dict:
    """Engine kwargs for a baseline checkpoint: VLLMEngine(**checkpoint(50)), or
    AutoModelForCausalLM.from_pretrained(**checkpoint(50)) after renaming model -> pretrained_model_name_or_path."""
    assert step in BASELINE_STEPS, step
    return {"model": BASELINE_HF_REPO, "revision": f"step-{step:03d}"}


def run_dir(run: str) -> Path:
    return RESULTS_DIR / run


def _open(path: Path):
    return gzip.open(path, "rt") if path.suffix == ".gz" else open(path)


def _find(path: Path) -> Path:
    """Accept either the plain or the .gz version of a file."""
    for p in (path, path.with_name(path.name + ".gz")):
        if p.exists():
            return p
    raise FileNotFoundError(path)


def read_jsonl(path: str | Path) -> list[dict]:
    with _open(_find(Path(path))) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_engine_log(run: str, step: int) -> tuple[list[EngineStepLog], float]:
    """One GRPO step's engine log -> (step logs, t_start), ready for interface.phase_split."""
    recs = read_jsonl(run_dir(run) / "engine_logs" / f"step_{step:04d}.jsonl")
    logs = [EngineStepLog(**{k: r[k] for k in _LOG_FIELDS if k in r}) for r in recs]
    return logs, (recs[0]["t_start"] if recs else 0.0)


def engine_log_steps(run: str) -> list[int]:
    return sorted(int(p.name.split("_")[1].split(".")[0]) for p in (run_dir(run) / "engine_logs").glob("step_*.jsonl*"))


def load_metrics(run: str) -> list[dict]:
    """Per-step training metrics (the W&B history), sorted by step."""
    return sorted(read_jsonl(run_dir(run) / "metrics.jsonl"), key=lambda r: r["step"])


def load_evals(run: str) -> dict[int, dict]:
    return {int(p.stem.split("_")[1]): json.loads(p.read_text()) for p in sorted((run_dir(run) / "evals").glob("step_*.json"))}


def load_drift_summary(run: str = BASELINE_RUN) -> dict:
    return json.loads((run_dir(run) / "drift" / "drift_summary.json").read_text())
