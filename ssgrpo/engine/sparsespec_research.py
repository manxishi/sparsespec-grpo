"""B's research jobs: the SparseSpec side of RQ1, RQ2 and RQ4 on C's harness.

Each preset mirrors C's vLLM preset in ``modal_app/bench.py`` (same prompts,
checkpoints, n, seeds, caps; ``tests/test_sparsespec_research.py`` checks that),
with the run names C asked for on the team board. ``-full`` presets are the
speculation-off arm: the same SparseSpec engine with ``kv_cache="full"``.
"""

from __future__ import annotations

from ssgrpo import config as C
from ssgrpo.bench.jobs import GenJob

FACTORY = "ssgrpo.engine.sparsespec_engine:SparseSpecEngine"
RQ4_CKPTS = (0, 50, 100)
# RQ1 at the training configuration: baseline step k was sampled from the checkpoint of step k-1.
TRAIN_PAIRS = ((1, 0), (26, 25), (51, 50), (76, 75))
SWEEP_BATCHES, SWEEP_CAPS = (32, 64, 128, 256), (16384, 8192, 4096)
# C's vLLM RQ4 runs used max_num_seqs=256. The SparseSpec side keeps the training
# concurrency of 128: a 1,600-request set already needs about 0.74-0.83M resident KV
# tokens at 128 (estimated from C's sample lengths) against a 0.52M GPU pool, so some
# requests are parked on the host throughout, and 256 would park far more. In exact
# arithmetic, concurrency changes scheduling, not the distribution each response is
# sampled from. Phase fields in these runs' summaries use total=1,600 requests;
# recompute phases with total=128 when analysing them.
RQ_CONCURRENCY = C.ROLLOUTS_PER_STEP


def _mode(kv_cache: str) -> tuple[str, dict]:
    if kv_cache == "sparse":
        return "", {}
    if kv_cache in ("full", "streaming"):
        return f"-{kv_cache}", {"kv_cache": kv_cache}
    raise ValueError(f"Unknown cache mode {kv_cache}")


def rq1_rerun(kv_cache: str = "sparse") -> list[GenJob]:
    suffix, extra = _mode(kv_cache)
    return [GenJob(run=f"rq1-sparsespec{suffix}", label=f"train-step{step}", ckpt=ckpt, prompts=f"train_step:{step}",
                   n=C.SAMPLES_PER_PROMPT, seed=0, engine_kwargs={"max_num_seqs": C.ROLLOUTS_PER_STEP, **extra},
                   save_resp_ids=False, log_step=step) for step, ckpt in TRAIN_PAIRS]


def rq1_sweep(kv_cache: str = "sparse") -> list[GenJob]:
    suffix, extra = _mode(kv_cache)
    return [GenJob(run=f"rq1-sweep-sparsespec{suffix}", label=f"bs{bs}-cap{cap // 1024}k", ckpt=0,
                   prompts=f"train[:{bs // 8}]", n=8, max_tokens=cap, seed=0,
                   engine_kwargs={"max_num_seqs": bs, **extra}, save_resp_ids=False)
            for bs in SWEEP_BATCHES for cap in SWEEP_CAPS]


def rq4(kv_cache: str = "sparse", seed: int = 0) -> list[GenJob]:
    suffix, extra = _mode(kv_cache)
    return [GenJob(run=f"rq4-sparsespec{suffix}-seed{seed}", label=f"step{k:03d}", ckpt=k, prompts="rq4",
                   n=C.SAMPLES_PER_PROMPT, seed=seed, engine_kwargs={"max_num_seqs": RQ_CONCURRENCY, **extra},
                   save_resp_ids=True) for k in RQ4_CKPTS]


def rq2_t065(kv_cache: str = "sparse") -> list[GenJob]:
    """Acceptance at T=0.65 (the SparseSpec paper's setting); T=1.0 comes from the RQ4 runs."""
    suffix, extra = _mode(kv_cache)
    return [GenJob(run=f"rq2-sparsespec{suffix}-t065-seed0", label=f"step{k:03d}", ckpt=k, prompts="rq4",
                   n=C.SAMPLES_PER_PROMPT, temperature=0.65, seed=0,
                   engine_kwargs={"max_num_seqs": RQ_CONCURRENCY, **extra}, save_resp_ids=True) for k in RQ4_CKPTS]


def presets() -> dict[str, list[GenJob]]:
    return {
        "rq1-rerun": rq1_rerun(), "rq1-sweep": rq1_sweep(),
        "rq1-rerun-full": rq1_rerun("full"), "rq1-sweep-full": rq1_sweep("full"),
        "rq4": rq4(), "rq2-t065": rq2_t065(),
        # Extensions: streaming drafter at T=1.0; full-cache RQ4 control at step 0.
        "rq4-streaming": rq4("streaming"), "rq4-full-step0": rq4("full")[:1],
        "debug": [GenJob(run="debug-sparsespec", label="rq4-8x2-2k", ckpt=0, prompts="rq4[:8]", n=2, max_tokens=2048,
                         seed=0, engine_kwargs={"max_num_seqs": 16, "kv_capacity": 65536})],
    }
