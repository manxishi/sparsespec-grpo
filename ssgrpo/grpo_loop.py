"""Engine-agnostic GRPO training loop, shared by the vLLM baseline and the SparseSpec arm.

One process drives everything:
  GPU 0: rollout engine, in its own process behind ``EngineClient`` (any ``Engine``)
  GPU 1: trainer (HF transformers, fp32 master weights), reward, logging, checkpoints

The loop knows nothing about Modal or a particular engine. A Modal wrapper builds a
``LoopConfig`` and passes its Volume hooks:

    from ssgrpo.config import TrainConfig
    from ssgrpo.grpo_loop import LoopConfig, run_grpo

    cfg = LoopConfig(
        run="sparsespec-seed0",
        run_dir=f"/vol/runs/sparsespec-seed0",
        train=TrainConfig(steps=30, export_steps=()),
        engine_factory="ssgrpo.engine.sparsespec_engine:SparseSpecEngine",
        engine_kwargs={...},              # passed to the engine constructor on GPU 0
        sync_test_cold_kwargs={...},      # extra kwargs for the cold engine in the sync test
        env_modules=("torch",),           # extra package versions to record (e.g. your SparseSpec module)
        use_wandb=False,
    )
    run_grpo(cfg, commit=vol.commit, reload=vol.reload)

What an engine needs beyond the shared ``Engine`` protocol (docs/INTERFACES.md):
  * ``model=<path>`` constructor kwarg, used by the weight-sync test's cold engine;
  * ``prompt_logprobs(token_ids) -> list[float]`` (positions 1..L-1), only for ``sync_test``;
  * ``Rollout.logprobs`` is optional; without it ``train/vllm_logprob_gap`` is NaN
    (the key keeps its baseline name; for other engines it is the engine-vs-trainer gap);
  * ``RolloutResult.meta["engine"]`` names the engine in the engine logs.

Outputs under ``run_dir`` (the layout of ``results/<run>/``, see results/README.md):
  config.json                  train/fixed settings, environment, engine info
  metrics.jsonl                one line per GRPO step, the same keys as the W&B history
  engine_logs/step_XXXX.jsonl  engine log schema v1, one file per step
  exports/step_XXX/            HF bf16 checkpoints at ``train.export_steps``
  state/state.pt               resume state (trainer, optimizer, RNG, step), every ``train.resume_every`` steps
  sync_test.json               if ``sync_test``

Resume: if ``state/state.pt`` exists the loop continues from it, and drops the
``metrics.jsonl`` rows after that step (they are re-run). ``train.resume_every <= 0``
disables state saves entirely (smoke tests).
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ssgrpo import config as C
from ssgrpo.config import TrainConfig
from ssgrpo.engine.interface import RolloutResult, phase_split

VLLM_FACTORY = "ssgrpo.engine.vllm_engine:VLLMEngine"
GPU_PIN = "H100!:2"
# Cold engine in the vLLM sync test: shares GPU 1 with the trainer, so it gets a small memory budget.
VLLM_SYNC_TEST_COLD_KWARGS = {"gpu_memory_utilization": 0.30, "max_num_seqs": C.ROLLOUTS_PER_STEP}


@dataclass
class LoopConfig:
    run: str
    run_dir: str | Path
    train: TrainConfig = field(default_factory=TrainConfig)
    engine_factory: str = VLLM_FACTORY
    engine_kwargs: dict = field(default_factory=lambda: {"max_num_seqs": C.ROLLOUTS_PER_STEP})
    use_wandb: bool = True
    wandb_project: str = "sparsespec-grpo"
    # Weight-sync test before step 1: in-place reload vs a cold engine on GPU 1.
    sync_test: bool = False
    # Extra kwargs for that cold engine (besides model=<export dir>).
    sync_test_cold_kwargs: dict = field(default_factory=lambda: dict(VLLM_SYNC_TEST_COLD_KWARGS))
    crash_after: int = -1  # resume test: raise once after this step
    env_modules: tuple[str, ...] = ("vllm",)  # package versions recorded in config.json besides torch/transformers
    gpu_pin: str = GPU_PIN
    git_sha: str = "unknown"
    reward_workers: int = 12


# ============================================================================ helpers (also used by smoke tests)
def env_info(modules: tuple[str, ...] = ("vllm",), gpu_pin: str = GPU_PIN, git_sha: str | None = None) -> dict:
    import importlib
    import subprocess

    import torch
    import transformers

    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    out = {m: str(getattr(importlib.import_module(m), "__version__", "?")) for m in modules}
    out.update(
        {
            "torch": str(torch.__version__),
            "transformers": str(transformers.__version__),
            "cuda": str(torch.version.cuda),
            "gpus": gpu,
            "git_sha": git_sha or os.environ.get("GIT_SHA", "unknown"),
            "modal_gpu_pin": gpu_pin,
        }
    )
    return out


def jsonable(x):
    """Return values must unpickle locally without torch/vllm installed."""
    return json.loads(json.dumps(x, default=str))


def load_train_examples(tokenizer, seed: int):
    from ssgrpo.data import filter_by_prompt_len, load_math_train, train_order

    return train_order(filter_by_prompt_len(tokenizer, load_math_train()), seed=seed)


def _pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))] if xs else 0


def rollout_metrics(res: RolloutResult, total_seqs: int) -> dict:
    L = [len(r.token_ids) for r in res.rollouts]
    wall = res.t_end - res.t_start
    ps = phase_split(res.step_logs, res.t_start, total_seqs, C.TAIL_ACTIVE_FRACTION)
    return {
        "len/mean": sum(L) / len(L),
        "len/p50": _pct(L, 0.5),
        "len/p90": _pct(L, 0.9),
        "len/max": max(L),
        "len/truncation_rate": sum(r.finish_reason == "length" for r in res.rollouts) / len(L),
        "time/rollout_s": wall,
        "time/rollout_full_batch_s": ps["full_s"],
        "time/rollout_tail_s": ps["tail_s"],
        "rollout/tokens_per_s": sum(L) / wall if wall > 0 else 0.0,
        "rollout/full_batch_tokens_per_s": ps["full_tokens"] / ps["full_s"] if ps["full_s"] > 0 else 0.0,
        "rollout/tail_tokens_per_s": ps["tail_tokens"] / ps["tail_s"] if ps["tail_s"] > 0 else 0.0,
        "rollout/decode_steps": len(res.step_logs),
        "rollout/tail_steps": ps["tail_steps"],
        "rollout/tail_ms_per_step": 1000 * ps["tail_s"] / ps["tail_steps"] if ps["tail_steps"] else 0.0,
    }


def truncate_metrics(path: str | Path, max_step: int) -> int:
    """Keep only rows with step <= max_step; returns how many rows were dropped.

    After a resume from the state saved at ``max_step``, later steps are re-run, so
    their old rows would otherwise appear twice."""
    path = Path(path)
    if not path.exists():
        return 0
    lines = [ln for ln in path.read_text().splitlines() if ln.strip()]
    keep = [ln for ln in lines if json.loads(ln)["step"] <= max_step]
    if len(keep) != len(lines):
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text("".join(ln + "\n" for ln in keep))
        os.replace(tmp, path)
    return len(lines) - len(keep)


def _noop() -> None:
    pass


# ============================================================================ the loop
def run_grpo(
    cfg: LoopConfig,
    *,
    commit: Callable[[], None] | None = None,
    reload: Callable[[], None] | None = None,
    on_export: Callable[[int, Path], Any] | None = None,
) -> dict:
    """Run (or resume) GRPO training. Returns {"run", "steps"}.

    commit / reload: persist / refresh the output storage (Modal: ``vol.commit`` / ``vol.reload``).
    on_export(step, path): called after each new checkpoint export, e.g. to spawn an eval.
    """
    from ssgrpo.engine.worker import EngineClient

    t_boot = time.time()
    # The rollout worker gets GPU 0 and is spawned before this process initializes
    # CUDA; this (trainer) process then uses GPU 1.
    engine = EngineClient(cfg.engine_factory, gpu="0", **cfg.engine_kwargs)
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"
    try:
        return _loop(cfg, engine, t_boot, commit or _noop, reload or _noop, on_export)
    finally:
        engine.close()


def _loop(cfg: LoopConfig, engine, t_boot: float, commit, reload, on_export) -> dict:
    import random
    import shutil
    import uuid
    from concurrent.futures import ProcessPoolExecutor

    import numpy as np
    import torch
    from transformers import AutoTokenizer

    from ssgrpo.engine.interface import write_step_logs
    from ssgrpo.reward import _score_one
    from ssgrpo.trainer import SeqItem, Trainer, group_advantages

    tc = cfg.train
    root = Path(cfg.run_dir)
    state_dir, export_dir, log_dir = root / "state", root / "exports", root / "engine_logs"
    for d in (state_dir, export_dir, log_dir):
        d.mkdir(parents=True, exist_ok=True)
    reload()

    random.seed(tc.seed)
    np.random.seed(tc.seed)
    torch.manual_seed(tc.seed)

    tok = AutoTokenizer.from_pretrained(C.MODEL_ID)
    examples = load_train_examples(tok, tc.seed)
    need = tc.steps * tc.prompts_per_step
    assert len(examples) >= need, (len(examples), need)

    trainer = Trainer(tc)
    step, wandb_id = 0, None
    state_file = state_dir / "state.pt"
    if state_file.exists():
        st = torch.load(state_file, map_location="cpu", weights_only=False)  # RNG states must stay CPU ByteTensors
        trainer.load_state_dict(st["trainer"])
        step, wandb_id = st["step"], st["wandb_id"]
        random.setstate(st["rng"]["py"])
        np.random.set_state(st["rng"]["np"])
        torch.set_rng_state(st["rng"]["torch"])
        torch.cuda.set_rng_state(st["rng"]["cuda"])
        assert st["cursor"] == step * tc.prompts_per_step
        del st
        print(f"[resume] from step {step}")
    metrics_file = root / "metrics.jsonl"
    dropped = truncate_metrics(metrics_file, step)
    if dropped:
        print(f"[resume] dropped {dropped} metrics rows after step {step}")

    env = env_info(cfg.env_modules, cfg.gpu_pin, cfg.git_sha)
    run_config = {
        "train": tc.to_dict(),
        "fixed": C.fixed_settings(),
        "env": env,
        "engine": engine.info,
        "engine_factory": cfg.engine_factory,
        "engine_kwargs": cfg.engine_kwargs,
        "run": cfg.run,
    }
    (root / "config.json").write_text(json.dumps(run_config, indent=2, default=str))

    wandb = None
    if cfg.use_wandb:
        import wandb

        wandb.init(project=cfg.wandb_project, name=cfg.run, id=wandb_id or uuid.uuid4().hex[:12], resume="allow", config=run_config)
        wandb_id = wandb.run.id
        # Plot every metric against the GRPO step (reward/mean, len/*, time/*, train/*), also across resumes.
        wandb.define_metric("step")
        wandb.define_metric("*", step_metric="step")

    # The engine starts from the HF base weights; after a resume, push the trainer's weights.
    sync_dir = "/tmp/sync"
    if step > 0:
        trainer.export_bf16(sync_dir, with_tokenizer=False)
        engine.load_weights(sync_dir)
    print(f"[boot] {time.time() - t_boot:.0f}s; env={env}")

    def export(step_k: int):
        dst = export_dir / f"step_{step_k:03d}"
        if (dst / "model.safetensors").exists():
            return
        trainer.export_bf16(dst, with_tokenizer=True)
        commit()
        if on_export is not None:
            on_export(step_k, dst)

    if step == 0 and 0 in tc.export_steps:
        export(0)

    if cfg.sync_test and step == 0:
        sync_res = weight_sync_test(trainer, engine, tok, examples, sync_dir, cfg.engine_factory, cfg.sync_test_cold_kwargs)
        if wandb is not None:
            wandb.summary["sync_test"] = sync_res
        (root / "sync_test.json").write_text(json.dumps(sync_res, indent=2))
        commit()

    n = tc.samples_per_prompt
    pool = ProcessPoolExecutor(max_workers=cfg.reward_workers)
    try:
        while step < tc.steps:
            t_step = time.time()
            batch = examples[step * tc.prompts_per_step : (step + 1) * tc.prompts_per_step]
            res = engine.generate([e["prompt_ids"] for e in batch], n, C.ROLLOUT_TEMPERATURE, tc.max_tokens)
            t_roll = time.time() - t_step

            t0 = time.time()
            texts = [tok.decode(r.token_ids, skip_special_tokens=False) for r in res.rollouts]
            golds = [e["answer"] for e in batch for _ in range(n)]
            rewards = list(pool.map(_score_one, [(t, g, r.finish_reason) for t, g, r in zip(texts, golds, res.rollouts)], chunksize=4))
            adv, frac_equal = group_advantages(rewards, n, tc.adv_eps)
            t_reward = time.time() - t0

            items = [
                SeqItem(prompt_ids=batch[i // n]["prompt_ids"], resp_ids=r.token_ids, adv=a, engine_logprobs=r.logprobs)
                for i, (r, a) in enumerate(zip(res.rollouts, adv))
            ]
            tm = trainer.train_step(items)
            step += 1

            sync_s = trainer.export_bf16(sync_dir, with_tokenizer=False)
            sync_s += engine.load_weights(sync_dir)

            t0 = time.time()
            with open(log_dir / f"step_{step:04d}.jsonl", "w") as f:
                write_step_logs(f, res.step_logs, run=cfg.run, step=step, engine=res.meta.get("engine", "unknown"), t_start=res.t_start)
            metrics = {
                "step": step,
                "reward/mean": sum(rewards) / len(rewards),
                "reward/frac_groups_all_equal": frac_equal,
                "reward/frac_groups_all_zero": sum(all(x == 0 for x in rewards[i : i + n]) for i in range(0, len(rewards), n)) / tc.prompts_per_step,
                "time/reward_s": t_reward,
                "time/sync_s": sync_s,
                "time/rollout_call_s": t_roll,
                **rollout_metrics(res, len(res.rollouts)),
                **tm,
            }
            if step in tc.export_steps:
                export(step)
            save_state = tc.resume_every > 0 and (step % tc.resume_every == 0 or step == tc.steps)
            if save_state:
                tmp = state_dir / "state.pt.tmp"
                torch.save(
                    {
                        "trainer": trainer.state_dict(),
                        "step": step,
                        "cursor": step * tc.prompts_per_step,
                        "wandb_id": wandb_id,
                        "rng": {"py": random.getstate(), "np": np.random.get_state(), "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state()},
                    },
                    tmp,
                )
                os.replace(tmp, state_file)
                if wandb is not None:
                    art = wandb.Artifact(f"engine-logs-{cfg.run}", type="engine-logs")
                    art.add_dir(str(log_dir))
                    wandb.log_artifact(art)
            commit()
            metrics["time/other_s"] = time.time() - t0
            metrics["time/step_s"] = time.time() - t_step
            with open(metrics_file, "a") as f:
                f.write(json.dumps(metrics) + "\n")
            if save_state:
                commit()  # make this row durable along with the state it belongs to
            if wandb is not None:
                wandb.log(metrics, step=step)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics.items() if not k.startswith("mem/")}))

            if cfg.crash_after > 0 and step == cfg.crash_after and not (root / "crashed_once").exists():
                (root / "crashed_once").write_text("1")
                commit()
                raise RuntimeError(f"[resume test] deliberate crash after step {step}")
    finally:
        pool.shutdown()

    commit()
    if wandb is not None:
        wandb.finish()
    shutil.rmtree(sync_dir, ignore_errors=True)
    return jsonable({"run": cfg.run, "steps": step})


# ============================================================================ weight-sync check
def weight_sync_test(trainer, engine, tok, examples, sync_dir, engine_factory: str = VLLM_FACTORY, cold_engine_kwargs: dict | None = None) -> dict:
    """Weight-sync check (in-place reload vs a cold engine: mean abs logprob diff < 1e-3 and mean change > 1e-2).

    PRIMARY (pass/fail): after the in-place reload, the running engine must produce
    the same prompt log-probs as a FRESH engine cold-started from the same exported
    files. Same engine, same kernels, so a correct sync matches essentially exactly;
    a missed, partial or stale load (unmapped fused qkv / gate_up tensors, tied
    lm_head, stale prefix cache) shows up as a clear gap.
    Pass: mean |in-place - cold| < 1e-3 and the update is visible (mean change > 1e-2).

    SECONDARY (reported): the engine-vs-trainer gap must not grow because of the sync
    (g1 - g0 <= 0.01) and must be small relative to the update (g1 <= 0.1 * change).
    The absolute vLLM-vs-trainer gap (~0.026 before any update) is bf16-engine vs
    fp32-master-trainer numerics; it is logged every step as train/vllm_logprob_gap
    and is not a pass/fail threshold.

    The engine must implement ``prompt_logprobs(token_ids)`` and accept ``model=<path>``.
    """
    import statistics

    import torch

    from ssgrpo.engine.worker import EngineClient
    from ssgrpo.trainer import SeqItem

    if cold_engine_kwargs is None:
        cold_engine_kwargs = VLLM_SYNC_TEST_COLD_KWARGS

    def gap(a, b):
        d = [abs(x - y) for x, y in zip(a, b)]
        return {"mean": sum(d) / len(d), "median": statistics.median(d), "max": max(d)}

    def trainer_lp(ids):
        with torch.no_grad():
            lp, _ = trainer.seq_logprobs(ids[:1], ids[1:], grad=False)
        return lp.tolist()

    # Fixed text: prompt + the gold solution as a "response" (~a few hundred tokens).
    ex = examples[-1]
    P = len(ex["prompt_ids"])
    text_ids = ex["prompt_ids"] + tok("<think>\n" + ex["solution"] + "\n</think>\n\n", add_special_tokens=False)["input_ids"]

    before_v = engine.call("prompt_logprobs", text_ids)
    before_t = trainer_lp(text_ids)

    lr0 = trainer.cfg.lr
    trainer.cfg.lr = 1e-5  # one large dummy update so the change is clearly visible
    trainer.train_step([SeqItem(prompt_ids=text_ids[:P], resp_ids=text_ids[P:], adv=1.0)])
    trainer.cfg.lr = lr0
    trainer.export_bf16(sync_dir, with_tokenizer=True)
    engine.load_weights(sync_dir)  # in-place reload + cache reset (the path training uses)

    after_inplace = engine.call("prompt_logprobs", text_ids)
    after_t = trainer_lp(text_ids)

    # Cold engine on the trainer GPU (GPU 1), same settings except a small memory budget.
    torch.cuda.empty_cache()
    t0 = time.time()
    cold = EngineClient(engine_factory, gpu="1", model=sync_dir, **cold_engine_kwargs)
    after_cold = cold.call("prompt_logprobs", text_ids)
    cold.close()
    torch.cuda.empty_cache()
    t_cold = time.time() - t0

    r = {
        "n_tokens": len(after_inplace),
        "inplace_vs_cold": gap(after_inplace, after_cold),
        "change_vllm": gap(after_inplace, before_v),
        "g0_vllm_vs_trainer_before": gap(before_v, before_t),
        "g1_vllm_vs_trainer_after": gap(after_inplace, after_t),
        "cold_engine_s": t_cold,
    }
    r["primary_pass"] = r["inplace_vs_cold"]["mean"] < 1e-3 and r["change_vllm"]["mean"] > 1e-2
    r["secondary_gap_growth"] = r["g1_vllm_vs_trainer_after"]["mean"] - r["g0_vllm_vs_trainer_before"]["mean"]
    r["secondary_pass"] = r["secondary_gap_growth"] <= 0.01 and r["g1_vllm_vs_trainer_after"]["mean"] <= 0.1 * r["change_vllm"]["mean"]
    print("[sync-test] " + json.dumps(r))
    return r
