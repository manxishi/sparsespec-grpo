"""B's EAGLE-3 jobs: a separately trained drafter on vLLM (A's extension, team board 2026-12-02).

The engine is the baseline ``VLLMEngine`` with one extra setting, ``speculative_config``.
Each preset mirrors an existing one (same prompts, checkpoints, seeds and caps;
``tests/test_eagle3_research.py`` checks that), so EAGLE-3 can be put next to plain vLLM
and SparseSpec:

  acceptance  the 200 RQ4 held-out prompts x 2 samples at checkpoints 0/50/100, 128
              concurrent as in B's SparseSpec sets. Two samples per prompt is enough for
              a per-token acceptance rate (A's spec); the sets are also scored by the
              common scorer as a rough check that speculation left the samples alone.
  rq1-rerun   the four RQ1 training batches (steps 1/26/51/76). It starts with a plain-vLLM
              rerun of batch 1 on this account: vLLM is reproducible for a fixed seed, so it
              must give the 885,779 tokens of results/rq1-vllm, and its time shows how this
              account and day compare with C's.
  rq1-sweep   the 16K-cap row of the RQ1 sweep (32/64/128/256 sequences).
  rq4-check   C's RQ4 job at checkpoint 0 with the drafter added: 200 prompts x 8 samples,
              256 concurrent, then the common scorer. It tests whether the small NLL shift
              seen in the 2-sample acceptance sets is real (plan on the team board,
              2026-12-12). Engine seed 2, so the set is independent of both vLLM reference
              sets (results/rq4-vllm-seed0, results/rq4-vllm-seed1).

The drafter was trained for base Qwen3-1.7B, which is byte-identical to our step-000, so
it is "a drafter trained before RL started". It stays frozen at every checkpoint.
"""

from __future__ import annotations

from ssgrpo import config as C
from ssgrpo.bench.jobs import GenJob, ScoreJob

FACTORY = "ssgrpo.engine.vllm_engine:VLLMEngine"
DRAFTER = "AngelSlim/Qwen3-1.7B_eagle3"
DRAFTER_SHA = "94441b48acc5804677ae12259617c83323b543a9"  # Hub commit, pinned 2026-12-12
# 2 draft tokens: the value in the drafter's own benchmark and in vLLM's EAGLE docs.
# Everything else is vLLM's default: greedy draft, standard rejection sampler.
SPECULATIVE_CONFIG = {"method": "eagle3", "model": DRAFTER, "revision": DRAFTER_SHA, "num_speculative_tokens": 2}

RQ4_CKPTS = (0, 50, 100)
TRAIN_PAIRS = ((1, 0), (26, 25), (51, 50), (76, 75))  # baseline step k was sampled from checkpoint k-1
SWEEP_BATCHES, SWEEP_CAP = (32, 64, 128, 256), 16384
ACCEPTANCE_SAMPLES = 2
ACCEPTANCE_RUN = "rq2-vllm-eagle3-seed0"
CHECK_SEED, CHECK_CONCURRENCY = 2, 256
CHECK_RUN = f"rq4-vllm-eagle3-seed{CHECK_SEED}"


def _kw(max_num_seqs: int) -> dict:
    return {"max_num_seqs": max_num_seqs, "speculative_config": dict(SPECULATIVE_CONFIG)}


def acceptance() -> list[GenJob]:
    return [GenJob(run=ACCEPTANCE_RUN, label=f"step{k:03d}", ckpt=k, prompts="rq4", n=ACCEPTANCE_SAMPLES, seed=0,
                   engine_kwargs=_kw(C.ROLLOUTS_PER_STEP), save_resp_ids=True) for k in RQ4_CKPTS]


def acceptance_scores() -> list[ScoreJob]:
    return [ScoreJob(run=ACCEPTANCE_RUN, label=f"step{k:03d}", ckpt=k) for k in RQ4_CKPTS]


def rq4_check() -> list[GenJob | ScoreJob]:
    return [GenJob(run=CHECK_RUN, label="step000", ckpt=0, prompts="rq4", n=C.SAMPLES_PER_PROMPT, seed=CHECK_SEED,
                   engine_kwargs=_kw(CHECK_CONCURRENCY), save_resp_ids=True),
            ScoreJob(run=CHECK_RUN, label="step000", ckpt=0)]


def rq1_rerun() -> list[GenJob]:
    return [GenJob(run="rq1-vllm-eagle3", label=f"train-step{step}", ckpt=ckpt, prompts=f"train_step:{step}",
                   n=C.SAMPLES_PER_PROMPT, seed=0, engine_kwargs=_kw(C.ROLLOUTS_PER_STEP),
                   save_resp_ids=False, log_step=step) for step, ckpt in TRAIN_PAIRS]


def plain_control() -> list[GenJob]:
    """C's rq1-rerun job (results/rq1-vllm), unchanged, on this account."""
    return [GenJob(run="rq1-vllm-control-b", label="train-step1", ckpt=0, prompts="train_step:1", n=C.SAMPLES_PER_PROMPT,
                   seed=0, engine_kwargs={"max_num_seqs": C.ROLLOUTS_PER_STEP}, save_resp_ids=False, log_step=1)]


def rq1_sweep() -> list[GenJob]:
    return [GenJob(run="rq1-sweep-vllm-eagle3", label=f"bs{bs}-cap{SWEEP_CAP // 1024}k", ckpt=0,
                   prompts=f"train[:{bs // 8}]", n=8, max_tokens=SWEEP_CAP, seed=0,
                   engine_kwargs=_kw(bs), save_resp_ids=False) for bs in SWEEP_BATCHES]


def debug() -> list[GenJob | ScoreJob]:
    """Under 10 minutes: 16 RQ4 prompts x 4 samples at a 2K cap, with the drafter and without
    (the second checks that the plain path through the wrapper is untouched), then both scored."""
    spec = dict(label="rq4-16x4-2k", ckpt=0, prompts="rq4[:16]", n=4, max_tokens=2048, seed=0)
    return [GenJob(run="debug-vllm-eagle3", engine_kwargs=_kw(64), **spec),
            GenJob(run="debug-vllm-plain", engine_kwargs={"max_num_seqs": 64}, **spec),
            ScoreJob(run="debug-vllm-eagle3", label=spec["label"], ckpt=0),
            ScoreJob(run="debug-vllm-plain", label=spec["label"], ckpt=0)]


def presets() -> dict[str, list[GenJob | ScoreJob]]:
    return {"debug": debug(), "acceptance": [*acceptance(), *acceptance_scores()],
            "rq1-rerun": [*plain_control(), *rq1_rerun()], "rq1-sweep": rq1_sweep(), "rq4-check": rq4_check()}
