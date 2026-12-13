"""Modal app for the vLLM baseline GRPO run.

One container, gpu="H100!:2":
  GPU 0: rollout worker (vLLM behind the shared Engine interface, own process)
  GPU 1: trainer (HF transformers, fp32 master weights), reward, logging, checkpoints

The GRPO loop itself lives in ssgrpo/grpo_loop.py (engine-agnostic); ``train`` here only
wires it to vLLM, the grpo-baseline Volume and the eval function.

Deploy once, then spawn jobs (they survive a closed laptop and retry on failure):

    modal deploy modal_app/baseline.py
    python -m modal_app.launch smoke_rollout            # Phase 5
    python -m modal_app.launch smoke_trainer            # Phase 6
    python -m modal_app.launch train --run smoke-p7 --steps 3 --max-tokens 4096 --sync-test --crash-after 2   # Phase 7
    python -m modal_app.launch train --run smoke-p8 --steps 5                                                 # Phase 8
    python -m modal_app.launch train --run baseline-vllm-seed0 --steps 100                                    # Phase 9
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import modal

from ssgrpo.grpo_loop import env_info, jsonable

APP_NAME = "sparsespec-grpo-baseline"
VLLM_VERSION = "0.33.0"
GPU_TRAIN = "H100!:2"  # "!" = never silently upgrade to H200. The SparseSpec arm must use the same pin.
GPU_SINGLE = "H100!"

VOL_PATH = "/vol"
HF_CACHE = "/root/.cache/huggingface"

image = (
    modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu22.04", add_python="3.12")
    .apt_install("git")
    .uv_pip_install(
        f"vllm=={VLLM_VERSION}",
        "transformers>=5.16.1,<5.21",
        "datasets==5.2.0",
        "math-verify[antlr4_13_2]==0.9.0",
        "wandb==0.31.2",
        "safetensors",
    )
    # Prebuilt FlashInfer kernels, so new containers don't JIT-compile them on startup.
    .run_commands("vllm download-kernels", gpu="H100")
    .env({"TOKENIZERS_PARALLELISM": "false", "PYTHONUNBUFFERED": "1", "HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_python_source("ssgrpo")
    .add_local_dir("data", "/root/data")
)

app = modal.App(APP_NAME, image=image)
vol = modal.Volume.from_name("grpo-baseline", create_if_missing=True)
hf_vol = modal.Volume.from_name("hf-cache", create_if_missing=True)
wandb_secret = modal.Secret.from_name("wandb")
VOLUMES = {VOL_PATH: vol, HF_CACHE: hf_vol}

WANDB_PROJECT = "sparsespec-grpo"


# ============================================================================ helpers
def _env_info() -> dict:
    return env_info(("vllm",), GPU_TRAIN)


# ============================================================================ Phase 5: rollout worker alone
@app.function(gpu=GPU_SINGLE, volumes=VOLUMES, secrets=[wandb_secret], timeout=3 * 3600, cpu=8, memory=65536, scaledown_window=2)
def smoke_rollout(prompts: int = 16, n: int = 8, max_tokens: int = 2048, out_name: str = "smoke_p5") -> dict:
    import json

    from transformers import AutoTokenizer

    from ssgrpo import config as C
    from ssgrpo.engine.interface import write_step_logs
    from ssgrpo.engine.worker import EngineClient
    from ssgrpo.reward import score_batch

    from ssgrpo.grpo_loop import load_train_examples, rollout_metrics

    tok = AutoTokenizer.from_pretrained(C.MODEL_ID)
    ex = load_train_examples(tok, seed=0)[-prompts:]
    t0 = time.time()
    eng = EngineClient("ssgrpo.engine.vllm_engine:VLLMEngine", gpu="0", max_num_seqs=prompts * n)
    t_init = time.time() - t0
    res = eng.generate([e["prompt_ids"] for e in ex], n, C.ROLLOUT_TEMPERATURE, max_tokens)
    texts = [tok.decode(r.token_ids, skip_special_tokens=False) for r in res.rollouts]
    golds = [e["answer"] for e in ex for _ in range(n)]
    rewards = score_batch([(t, g, r.finish_reason) for t, g, r in zip(texts, golds, res.rollouts)], workers=8)
    m = rollout_metrics(res, prompts * n)
    m.update(
        {
            "engine_init_s": t_init,
            "reward_mean": sum(rewards) / len(rewards),
            "frac_with_think_close": sum("</think>" in t for t in texts) / len(texts),
            "frac_starting_think": sum(t.lstrip().startswith("<think>") for t in texts) / len(texts),
            "env": _env_info(),
            "engine": eng.info,
            "sample_text_head": texts[0][:400],
            "sample_text_tail": texts[0][-300:],
            "step_log_head": [vars(x) for x in res.step_logs[:3]],
            "step_log_tail": [vars(x) for x in res.step_logs[-3:]],
        }
    )
    out = Path(VOL_PATH) / "smoke" / out_name
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "engine_log.jsonl", "w") as f:
        write_step_logs(f, res.step_logs, run=out_name, step=0, engine=eng.info["name"], t_start=res.t_start)
    (out / "metrics.json").write_text(json.dumps(m, indent=2, default=str))
    vol.commit()
    eng.close()
    return jsonable(m)


# ============================================================================ Phase 6: trainer alone
@app.function(gpu=GPU_SINGLE, volumes=VOLUMES, timeout=2 * 3600, cpu=8, memory=98304, scaledown_window=2)
def smoke_trainer(seq_len: int = 17408) -> dict:
    import random

    import torch

    from ssgrpo.config import TrainConfig
    from ssgrpo.trainer import SeqItem, Trainer

    cfg = TrainConfig()
    tr = Trainer(cfg)
    rng = random.Random(0)
    out = {"env": _env_info()}

    # (a) one step on short synthetic rollouts (8 seqs x ~1K tokens, mixed advantages)
    items = [SeqItem(prompt_ids=[rng.randrange(1000, 50000) for _ in range(100)], resp_ids=[rng.randrange(1000, 50000) for _ in range(1000)], adv=(1.0 if i % 2 else -1.0)) for i in range(8)]
    m = tr.train_step(items)
    out["short"] = m
    assert all(map(lambda v: v == v and abs(v) != float("inf"), [m["train/nll"], m["train/grad_norm"]])), m

    # (b) memory test: one 17,408-token sequence (1,024 prompt + 16,384 response)
    torch.cuda.empty_cache()
    P = 1024
    big = [SeqItem(prompt_ids=[rng.randrange(1000, 50000) for _ in range(P)], resp_ids=[rng.randrange(1000, 50000) for _ in range(seq_len - P)], adv=1.0)]
    m2 = tr.train_step(big, nll_all=False)
    out["long"] = m2
    out["peak_gb_long"] = m2["mem/trainer_peak_gb"]
    out["R_train_tok_per_s_long"] = m2["train/tokens_per_s"]
    # export timing
    out["export_s"] = tr.export_bf16("/tmp/sync", with_tokenizer=False)
    print(out)
    return jsonable(out)


# ============================================================================ Phases 7-9: full loop
@app.function(
    gpu=GPU_TRAIN,
    volumes=VOLUMES,
    secrets=[wandb_secret],
    timeout=24 * 3600,
    cpu=16,
    memory=196608,
    retries=modal.Retries(initial_delay=0.0, max_retries=3),
    single_use_containers=True,
)
def train(
    run: str = "baseline-vllm-seed0",
    steps: int = 100,
    max_tokens: int = 16384,
    lr: float = 1e-6,
    seed: int = 0,
    sync_test: bool = False,
    crash_after: int = -1,
    resume_every: int = 10,
    export_steps: tuple = (0, 25, 50, 75, 100),
    run_evals: bool = True,
    use_wandb: bool = True,
    git_sha: str = "unknown",
) -> dict:
    """Thin Modal wrapper around ssgrpo.grpo_loop.run_grpo with the vLLM engine.

    Outputs go to runs/<run>/ on the grpo-baseline Volume. Each new export spawns an eval."""
    os.environ["GIT_SHA"] = git_sha
    from ssgrpo.config import TrainConfig
    from ssgrpo.grpo_loop import VLLM_FACTORY, LoopConfig, run_grpo

    cfg = LoopConfig(
        run=run,
        run_dir=Path(VOL_PATH) / "runs" / run,
        train=TrainConfig(steps=steps, seed=seed, lr=lr, max_tokens=max_tokens, resume_every=resume_every, export_steps=tuple(export_steps)),
        engine_factory=VLLM_FACTORY,
        engine_kwargs={"max_num_seqs": 128},
        use_wandb=use_wandb,
        wandb_project=WANDB_PROJECT,
        sync_test=sync_test,
        crash_after=crash_after,
        env_modules=("vllm",),
        gpu_pin=GPU_TRAIN,
        git_sha=git_sha,
    )
    eval_calls = []

    def on_export(step_k: int, _path):
        if run_evals:
            eval_calls.append(evaluate.spawn(run=run, step=step_k))

    out = run_grpo(cfg, commit=vol.commit, reload=vol.reload, on_export=on_export)
    for c in eval_calls:  # keep the app alive until evals finish
        try:
            c.get(timeout=4 * 3600)
        except Exception as e:  # noqa: BLE001
            print(f"[eval] {e}")
    return jsonable(out)


# ============================================================================ Checkpoint drift (for RQ2)
@app.function(gpu=GPU_SINGLE, volumes=VOLUMES, secrets=[wandb_secret], timeout=4 * 3600, cpu=8, memory=65536, scaledown_window=2)
def drift(run: str = "baseline-vllm-seed0", steps: tuple = (0, 25, 50, 75, 100), n_prompts: int = 200, sample_seed: int = 1234) -> dict:
    """How far has the policy moved? Forward KL from the step-0 policy, per token.

    1. Once: sample one response per prompt from the step-0 export on the first
       ``n_prompts`` RQ4 held-out prompts (never trained on), with the rollout
       sampling settings (T=1.0, top_p=1, no top-k, max 16,384 tokens).
    2. For each available export k: score those fixed samples under pi_k with the
       same vLLM engine (identical numerics across checkpoints).
    3. KL(pi_0 || pi_k) per token ~= NLL_k - NLL_0 on the step-0 samples
       (unbiased Monte Carlo estimate, since the samples come from pi_0 at T=1).
    Results are cached per checkpoint in runs/<run>/drift/drift.json, so re-running
    only scores new exports. Each engine runs in its own process (EngineClient),
    so GPU memory is fully released between checkpoints.
    """
    import statistics

    import wandb
    from transformers import AutoTokenizer

    from ssgrpo import config as C
    from ssgrpo.data import build_prompt_ids, load_rq4_heldout
    from ssgrpo.engine.worker import EngineClient

    vol.reload()
    root = Path(VOL_PATH) / "runs" / run
    ddir = root / "drift"
    ddir.mkdir(parents=True, exist_ok=True)

    def exp(k):
        return root / "exports" / f"step_{k:03d}"

    avail = [k for k in steps if (exp(k) / "model.safetensors").exists()]
    assert 0 in avail, "step_000 export is required"

    sample_file = ddir / "samples_step000.jsonl"
    if not sample_file.exists():
        tok = AutoTokenizer.from_pretrained(str(exp(0)))
        data = load_rq4_heldout()[:n_prompts]
        prompts = [build_prompt_ids(tok, d["problem"]) for d in data]
        eng = EngineClient("ssgrpo.engine.vllm_engine:VLLMEngine", gpu="0", model=str(exp(0)), seed=sample_seed, max_num_seqs=256, return_logprobs=False)
        res = eng.generate(prompts, 1, C.ROLLOUT_TEMPERATURE, C.MAX_RESPONSE_TOKENS)
        eng.close()
        with open(sample_file, "w") as f:
            for d, p, r in zip(data, prompts, res.rollouts):
                f.write(json.dumps({"id": d["id"], "prompt_ids": p, "resp_ids": r.token_ids, "finish_reason": r.finish_reason}) + "\n")
        vol.commit()
    samples = [json.loads(line) for line in open(sample_file)]
    items = [(s["prompt_ids"], s["resp_ids"]) for s in samples if s["resp_ids"]]

    out_file = ddir / "drift.json"
    cache = json.loads(out_file.read_text()) if out_file.exists() else {}
    new_steps = []
    for k in avail:
        if str(k) in cache:
            continue
        eng = EngineClient("ssgrpo.engine.vllm_engine:VLLMEngine", gpu="0", model=str(exp(k)), max_num_seqs=256, return_logprobs=False)
        scores = eng.call("score_responses", items)
        eng.close()
        cache[str(k)] = {"seq_logprob": [s for s, _ in scores], "seq_ntok": [n for _, n in scores]}
        new_steps.append(k)
        out_file.write_text(json.dumps(cache))  # persist each checkpoint as soon as it's scored
        vol.commit()

    base = cache["0"]
    ntok = sum(base["seq_ntok"])
    summary = {}
    for k in sorted(int(x) for x in cache if x.isdigit()):  # skip "_summary" / "_meta" entries
        c = cache[str(k)]
        nll = -sum(c["seq_logprob"]) / ntok
        seq_kl = [a - b for a, b in zip(base["seq_logprob"], c["seq_logprob"])]
        summary[k] = {
            "nll_per_token": nll,
            "kl_per_token": nll - (-sum(base["seq_logprob"]) / ntok),
            "kl_per_seq_mean": statistics.mean(seq_kl),
            "kl_per_seq_median": statistics.median(seq_kl),
        }
    cache["_summary"] = {str(k): v for k, v in summary.items()}
    cache["_meta"] = {"n_samples": len(items), "n_tokens": ntok, "sample_seed": sample_seed, "prompts": "rq4_heldout[:%d]" % n_prompts,
                      "sampling": {"temperature": C.ROLLOUT_TEMPERATURE, "top_p": C.ROLLOUT_TOP_P, "top_k": C.ROLLOUT_TOP_K, "max_tokens": C.MAX_RESPONSE_TOKENS}}
    out_file.write_text(json.dumps(cache))
    (ddir / "drift_summary.json").write_text(json.dumps({"meta": cache["_meta"], "summary": cache["_summary"]}, indent=2))
    vol.commit()

    if new_steps:
        wandb.init(project=WANDB_PROJECT, id=f"{run}-drift", name=f"{run}-drift", resume="allow", job_type="drift", config=cache["_meta"])
        wandb.define_metric("ckpt_step")
        wandb.define_metric("drift/*", step_metric="ckpt_step")
        for k in sorted(new_steps):
            v = summary[k]
            wandb.log({"ckpt_step": k, "drift/kl_per_token": v["kl_per_token"], "drift/nll_per_token": v["nll_per_token"], "drift/kl_per_seq_mean": v["kl_per_seq_mean"]})
        wandb.finish()
    print("[drift] " + json.dumps(summary))
    return jsonable({"meta": cache["_meta"], "summary": summary})


# ============================================================================ Phase 10: evals
@app.function(gpu=GPU_SINGLE, volumes=VOLUMES, secrets=[wandb_secret], timeout=4 * 3600, cpu=8, memory=65536, scaledown_window=2)
def evaluate(run: str, step: int, aime_n: int = 8) -> dict:
    import json

    import wandb
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    from ssgrpo import config as C
    from ssgrpo.data import build_prompt_ids, load_aime24, load_math500
    from ssgrpo.reward import score_batch

    vol.reload()
    path = Path(VOL_PATH) / "runs" / run / "exports" / f"step_{step:03d}"
    tok = AutoTokenizer.from_pretrained(str(path))
    llm = LLM(model=str(path), max_model_len=C.MAX_MODEL_LEN, max_num_seqs=256, seed=0, dtype="bfloat16")
    out = {"run": run, "step": step}
    for name, data, n in (("math500", load_math500(), 1), ("aime24", load_aime24(), aime_n)):
        sp = SamplingParams(n=n, temperature=C.EVAL_TEMPERATURE, top_p=C.EVAL_TOP_P, top_k=C.EVAL_TOP_K, max_tokens=C.MAX_RESPONSE_TOKENS, seed=0, skip_special_tokens=False)
        prompts = [{"prompt_token_ids": build_prompt_ids(tok, d["problem"])} for d in data]
        gens = llm.generate(prompts, sp)
        items = [(o.text, d["answer"], o.finish_reason) for d, g in zip(data, gens) for o in g.outputs]
        s = score_batch(items, workers=8)
        out[f"{name}/{'pass@1' if n == 1 else f'avg@{n}'}"] = sum(s) / len(s)
        out[f"{name}/mean_len"] = sum(len(o.token_ids) for g in gens for o in g.outputs) / len(items)
        out[f"{name}/truncation_rate"] = sum(o.finish_reason == "length" for g in gens for o in g.outputs) / len(items)
    (path.parent.parent / "evals").mkdir(exist_ok=True)
    (path.parent.parent / "evals" / f"step_{step:03d}.json").write_text(json.dumps(out, indent=2))
    vol.commit()
    wandb.init(project=WANDB_PROJECT, name=f"{run}-eval-step{step:03d}", group=f"{run}-evals", job_type="eval", config={"run": run, "step": step})
    wandb.log({"eval_step": step, **{k: v for k, v in out.items() if "/" in k}})
    wandb.finish()
    return jsonable(out)
