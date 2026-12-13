"""Modal app for the EAGLE-3 comparison: vLLM with a separately trained drafter.

Runs in any workspace. Needs no secrets: checkpoints and the drafter are public on the HF
Hub. Uses two Volumes in your workspace: ``eagle3-b`` (outputs, under results/<run>/; created
here, so nothing on an existing Volume is touched) and ``hf-cache`` (HF downloads).

    modal run --detach modal_app/eagle3.py --preset debug        # under 10 min, check first
    modal run --detach modal_app/eagle3.py --preset acceptance
    modal run --detach modal_app/eagle3.py --preset rq1-rerun
    modal run --detach modal_app/eagle3.py --preset rq1-sweep
    modal run --detach modal_app/eagle3.py --preset rq4-check

Pull the outputs into the repo, then commit them (results/README.md):

    modal volume get eagle3-b results/<run> results/ --force

Presets are in ssgrpo/engine/eagle3_research.py. One container per call: it runs the preset's
generation jobs in order, then its scoring jobs, so a closed laptop cannot lose the scoring.
Everything is resumable: re-running a preset skips labels already done on the Volume. No
automatic retries and a 90-minute limit per call, so a stuck job cannot run up cost; a call
that dies is relaunched by hand.

The image is the one in modal_app/bench.py and modal_app/baseline.py (same pins), so the
plain-vLLM and EAGLE-3 numbers come from the same software.
"""

from __future__ import annotations

import subprocess
from dataclasses import asdict

import modal

from ssgrpo.bench.jobs import GenJob, ScoreJob

APP_NAME = "sparsespec-grpo-eagle3"
VLLM_VERSION = "0.33.0"
GPU = "H100!"  # "!" = never silently upgrade to H200
VOL_PATH = "/vol"
OUT_ROOT = f"{VOL_PATH}/results"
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
    .run_commands("vllm download-kernels", gpu="H100")
    .env({"TOKENIZERS_PARALLELISM": "false", "PYTHONUNBUFFERED": "1", "HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_python_source("ssgrpo")
    .add_local_dir("data", "/root/data")
)

app = modal.App(APP_NAME, image=image)
vol = modal.Volume.from_name("eagle3-b", create_if_missing=True)
hf_vol = modal.Volume.from_name("hf-cache", create_if_missing=True)
VOLUMES = {VOL_PATH: vol, HF_CACHE: hf_vol}
FN_KW = dict(gpu=GPU, cpu=8, memory=32768, volumes=VOLUMES, scaledown_window=2, retries=0, max_containers=4)


def _commit():
    vol.commit()
    hf_vol.commit()


@app.function(timeout=90 * 60, **FN_KW)
def run(gen: list[dict], score: list[dict], git_sha: str = "unknown", command: str = "") -> dict:
    """Generation jobs, then scoring jobs (the common plain-vLLM scorer), in one container."""
    from ssgrpo.bench.jobs import run_gen_jobs, run_score_jobs
    from ssgrpo.engine.eagle3_research import DRAFTER, DRAFTER_SHA
    from ssgrpo.grpo_loop import env_info, jsonable

    vol.reload()
    env = {**env_info(("vllm",), GPU, git_sha), "command": command}
    with_drafter, out = {**env, "drafter": DRAFTER, "drafter_sha": DRAFTER_SHA}, {}
    jobs = [GenJob(**j) for j in gen]
    for run_name in dict.fromkeys(j.run for j in jobs):  # one meta.json per run: record the drafter only where one was used
        mine = [j for j in jobs if j.run == run_name]
        drafted = any("speculative_config" in j.engine_kwargs for j in mine)
        out.update(run_gen_jobs(mine, OUT_ROOT, commit=_commit, env=with_drafter if drafted else env))
    if score:
        out.update(run_score_jobs([ScoreJob(**j) for j in score], OUT_ROOT, commit=_commit))
    return jsonable(out)


def git_sha() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "ssgrpo", "modal_app"], capture_output=True, text=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except Exception:  # noqa: BLE001
        return "unknown"


@app.local_entrypoint()
def main(preset: str):
    import json

    from ssgrpo.engine.eagle3_research import presets

    jobs = presets()[preset]
    sha = git_sha()
    gen = [asdict(j) for j in jobs if isinstance(j, GenJob)]
    sc = [asdict(j) for j in jobs if isinstance(j, ScoreJob)]
    out = run.remote(gen, sc, sha, f"modal run --detach modal_app/eagle3.py --preset {preset}")
    print(json.dumps(out, indent=2, default=str))
    for name in sorted({j.run for j in jobs}):
        print(f"Pull with: modal volume get eagle3-b results/{name} results/ --force")
