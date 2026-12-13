"""Shared rollout-engine interface. Both the vLLM and SparseSpec wrappers implement it.

Contract (see docs/INTERFACES.md for the full write-up):

    engine.generate(prompts, n, temperature, max_tokens) -> RolloutResult
    engine.load_weights(path) -> float  (seconds taken)

* ``prompts`` are already-tokenized prompt token ids (list[list[int]]), so both
  engines see byte-identical inputs. The trainer owns chat templating.
* The result's ``rollouts`` list is prompt-major: rollouts for prompt i are
  ``rollouts[i*n:(i+1)*n]``.
* Sampling is pure: top_p=1.0, top_k=-1 (no truncation), at ``temperature``.
* ``load_weights(path)`` loads an HF-format bf16 safetensors directory and must
  invalidate any KV/prefix cache computed under old weights.
* ``RolloutResult.step_logs`` holds one EngineStepLog per decode step (vLLM)
  or draft/verify round (SparseSpec), buffered in memory during the rollout.

Nothing engine-specific (vLLM objects, CUDA tensors) may cross this boundary.
Everything here is plain Python data so it can be pickled over a pipe.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import IO, Iterable, Protocol, runtime_checkable

LOG_SCHEMA_VERSION = 1


@dataclass
class Rollout:
    token_ids: list[int]
    finish_reason: str  # "stop" (EOS / stop token) or "length" (hit max_tokens)
    # Optional: logprob of each sampled token under the engine (len == len(token_ids)).
    logprobs: list[float] | None = None


@dataclass
class EngineStepLog:
    """One line of the team's engine JSONL log.

    Required fields
      t                 wall-clock timestamp (time.time()) at the END of the step/round
      active_seqs       sequences still generating during this step/round
      tokens_emitted    output tokens appended across all sequences in this step/round
    SparseSpec only
      tokens_accepted   draft tokens accepted by verification in this round
      tokens_drafted    draft tokens proposed in this round
    Optional
      per_seq           per-sequence detail, e.g. [{"seq": i, "accepted": a, ...}];
                        use it for extension 3 (rejection vs entropy)
    """

    t: float
    active_seqs: int
    tokens_emitted: int
    tokens_accepted: int | None = None
    tokens_drafted: int | None = None
    per_seq: list[dict] | None = None


@dataclass
class RolloutResult:
    rollouts: list[Rollout]
    step_logs: list[EngineStepLog] = field(default_factory=list)
    t_start: float = 0.0  # time.time() when generate() began (before first step)
    t_end: float = 0.0
    meta: dict = field(default_factory=dict)  # engine name/version, settings, etc.


@runtime_checkable
class Engine(Protocol):
    def generate(
        self,
        prompts: list[list[int]],
        n: int,
        temperature: float,
        max_tokens: int,
    ) -> RolloutResult: ...

    def load_weights(self, path: str) -> float: ...


def write_step_logs(
    fh: IO[str],
    logs: Iterable[EngineStepLog],
    *,
    run: str,
    step: int,
    engine: str,
    t_start: float,
) -> None:
    """Write logs as JSONL. Every line also carries run/step/engine/t_start
    so files from different steps and arms can be concatenated freely."""
    for i, log in enumerate(logs):
        rec = {"v": LOG_SCHEMA_VERSION, "run": run, "step": step, "engine": engine, "t_start": t_start, "i": i}
        rec.update({k: v for k, v in asdict(log).items() if v is not None})
        fh.write(json.dumps(rec) + "\n")


def phase_split(logs: list[EngineStepLog], t_start: float, total_seqs: int, tail_frac: float) -> dict:
    """Split rollout wall-clock into full-batch and tail phases.

    Tail = steps where active_seqs < tail_frac * total_seqs. Returns seconds and
    token counts for each phase."""
    out = {"full_s": 0.0, "tail_s": 0.0, "full_tokens": 0, "tail_tokens": 0, "full_steps": 0, "tail_steps": 0}
    prev = t_start
    thresh = tail_frac * total_seqs
    for log in logs:
        dt = log.t - prev
        prev = log.t
        key = "tail" if log.active_seqs < thresh else "full"
        out[f"{key}_s"] += dt
        out[f"{key}_tokens"] += log.tokens_emitted
        out[f"{key}_steps"] += 1
    return out
