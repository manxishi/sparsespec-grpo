"""Modal app: vLLM generation/benchmark jobs and the common NLL scorer (RQ1, RQ4).

Runs in any workspace. Needs no secrets: checkpoints come from the public HF repo
``christykl/sparsespec-grpo-baseline``. Creates two Volumes in your workspace:
``bench-c`` (outputs, under results/<run>/) and ``hf-cache`` (HF downloads).

Run a preset (``--detach`` keeps it running if the laptop closes):

    modal run --detach modal_app/bench.py --preset debug
    modal run --detach modal_app/bench.py --preset rq4 --n 8
    modal run --detach modal_app/bench.py --preset score-rq4

Pull the outputs into the repo, then commit them (results/README.md):

    modal volume get bench-c results/<run> results/ --force

Presets (see PRESETS below): debug, rq4, noise, rq1-rerun, rq1-sweep, score-rq4, score-noise, score-sparsespec.
One container per call; jobs run in order inside it, sharing an engine where they can.
Everything is resumable: re-running a preset skips labels already done on the Volume.

B: the job logic is in ssgrpo/bench/ (engine-agnostic). For SparseSpec, call
``run_gen_jobs(jobs, out_root, factory="ssgrpo.engine.sparsespec_engine:SparseSpecEngine")``
from your own app with the same GenJob specs; C scores your samples with ``score``.
"""

from __future__ import annotations

import subprocess
from dataclasses import asdict

import modal

from ssgrpo.bench.jobs import GenJob, ScoreJob

APP_NAME = "sparsespec-grpo-bench"
VLLM_VERSION = "0.33.0"
GPU = "H100!"  # "!" = never silently upgrade to H200
VOL_PATH = "/vol"
OUT_ROOT = f"{VOL_PATH}/results"
HF_CACHE = "/root/.cache/huggingface"

# Same image as modal_app/baseline.py (vllm pinned, prebuilt kernels baked in).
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
    .run_commands("vllm download-kernels", gpu="H100")
    .env({"TOKENIZERS_PARALLELISM": "false", "PYTHONUNBUFFERED": "1", "HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_python_source("ssgrpo")
    .add_local_dir("data", "/root/data")
)

app = modal.App(APP_NAME, image=image)
vol = modal.Volume.from_name("bench-c", create_if_missing=True)
hf_vol = modal.Volume.from_name("hf-cache", create_if_missing=True)
VOLUMES = {VOL_PATH: vol, HF_CACHE: hf_vol}
FN_KW = dict(gpu=GPU, cpu=8, memory=32768, volumes=VOLUMES, scaledown_window=2, retries=modal.Retries(initial_delay=0.0, max_retries=1))


def _commit():
    vol.commit()
    hf_vol.commit()


@app.function(timeout=8 * 3600, **FN_KW)
def generate(jobs: list[dict], git_sha: str = "unknown", command: str = "") -> dict:
    from ssgrpo.bench.jobs import run_gen_jobs
    from ssgrpo.grpo_loop import env_info, jsonable

    vol.reload()
    env = {**env_info(("vllm",), GPU, git_sha), "command": command}
    return jsonable(run_gen_jobs([GenJob(**j) for j in jobs], OUT_ROOT, commit=_commit, env=env))


@app.function(timeout=4 * 3600, **FN_KW)
def score(jobs: list[dict], git_sha: str = "unknown") -> dict:
    from ssgrpo.bench.jobs import run_score_jobs
    from ssgrpo.grpo_loop import jsonable

    vol.reload()
    return jsonable(run_score_jobs([ScoreJob(**j) for j in jobs], OUT_ROOT, commit=_commit))


# ============================================================================ presets
RQ4_CKPTS = (0, 50, 100)


def _rq4_label(k: int) -> str:
    return f"step{k:03d}"


def presets(n: int = 8) -> dict[str, tuple[str, list]]:
    """name -> (function, jobs). n = samples per prompt for RQ4 (fixed by the power analysis)."""
    rq4_kw = {"max_num_seqs": 256}
    sweep = [
        GenJob(run="rq1-sweep-vllm", label=f"bs{bs}-cap{cap // 1024}k", ckpt=0, prompts=f"train[:{bs // 8}]", n=8,
               max_tokens=cap, seed=0, engine_kwargs={"max_num_seqs": bs}, save_resp_ids=False)
        for bs in (32, 64, 128, 256) for cap in (16384, 8192, 4096)
    ]
    return {
        # ~5 min: 8 RQ4 prompts x 2 samples, 2K cap, then score them. Checks the whole path end to end.
        "debug": ("both", [
            GenJob(run="debug-vllm", label="rq4-8x2-2k", ckpt=0, prompts="rq4[:8]", n=2, max_tokens=2048, seed=0, engine_kwargs={"max_num_seqs": 16}),
            ScoreJob(run="debug-vllm", label="rq4-8x2-2k", ckpt=0),
        ]),
        "rq4": ("generate", [GenJob(run="rq4-vllm-seed0", label=_rq4_label(k), ckpt=k, prompts="rq4", n=n, seed=0, engine_kwargs=rq4_kw) for k in RQ4_CKPTS]),
        "noise": ("generate", [GenJob(run="rq4-vllm-seed1", label=_rq4_label(0), ckpt=0, prompts="rq4", n=n, seed=1, engine_kwargs=rq4_kw)]),
        # Standalone rerun of baseline step 1 (in-loop timing vs harness timing).
        "rq1-rerun": ("generate", [GenJob(run="rq1-vllm", label="train-step1", ckpt=0, prompts="train_step:1", n=8, seed=0,
                                          engine_kwargs={"max_num_seqs": 128}, save_resp_ids=False, log_step=1)]),
        "rq1-sweep": ("generate", sweep),
        "score-rq4": ("score", [ScoreJob(run="rq4-vllm-seed0", label=_rq4_label(k), ckpt=k) for k in RQ4_CKPTS]),
        "score-noise": ("score", [ScoreJob(run="rq4-vllm-seed1", label=_rq4_label(0), ckpt=0)]),
        # B's SparseSpec RQ4 sets: upload meta.json + samples/ to the Volume first
        # (modal volume put bench-c results/rq4-sparsespec-seed0/... results/rq4-sparsespec-seed0/...).
        "score-sparsespec": ("score", [ScoreJob(run="rq4-sparsespec-seed0", label=_rq4_label(k), ckpt=k) for k in RQ4_CKPTS]),
    }


def git_sha() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "ssgrpo", "modal_app"], capture_output=True, text=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except Exception:  # noqa: BLE001
        return "unknown"


@app.local_entrypoint()
def main(preset: str, n: int = 8):
    import json

    fn, jobs = presets(n)[preset]
    sha = git_sha()
    gen = [asdict(j) for j in jobs if isinstance(j, GenJob)]
    sc = [asdict(j) for j in jobs if isinstance(j, ScoreJob)]
    out = {}
    if gen:
        out.update(generate.remote(gen, sha, f"modal run modal_app/bench.py --preset {preset} --n {n}"))
    if sc:
        out.update(score.remote(sc, sha))
    print(json.dumps(out, indent=2, default=str))
    print(f"\nPull with: modal volume get bench-c results/{jobs[0].run} results/ --force")
