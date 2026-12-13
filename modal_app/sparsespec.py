"""Modal app: the SparseSpec engine image, its validation jobs, and the research runs.

Needs no secrets: the baseline checkpoints are public on the Hugging Face Hub. Creates two
Volumes in your workspace: ``sparsespec-b`` (outputs) and ``hf-cache`` (HF downloads).
The file defines several Modal apps; pick a job with ``::<entry point>``.

Preflight and build (no research data):

    modal run modal_app/sparsespec.py::check_connectivity     # CPU only: can we read the checkpoints?
    modal run --detach modal_app/sparsespec.py::main          # GPU dependency probe

Research runs (the SparseSpec side of RQ1, RQ2, RQ4, and the RQ3 training arm). Presets are in
``ssgrpo/engine/sparsespec_research.py``:

    modal run --detach modal_app/sparsespec.py::research --preset rq4 --portable
    modal run --detach modal_app/sparsespec.py::train --portable             # 30 GRPO steps, 2x H100

``--portable`` builds the engine image from the definition in this file. Without it, set
``SPARSESPEC_DIAGNOSTIC_IMAGE`` to the id of an image already built in your workspace; our runs
did that (docs/sparsespec/BUILD.md). The other entry points (``smoke``, ``numerics``,
``fast_validation``, ``graph_sync``, ...) are the engine-validation jobs behind
``results/sparsespec-*-v*``; docs/sparsespec/BUILD.md says what each one checked.
"""

from __future__ import annotations

import json
import os
import subprocess

import modal

from ssgrpo.engine.sparsespec_build import build_dependencies, prepare_source
from ssgrpo.engine.sparsespec_validation import warmup

APP_NAME = "sparsespec-grpo-sparsespec"

preflight_image = modal.Image.debian_slim(python_version="3.12").add_local_python_source("ssgrpo")
connectivity_app = modal.App(APP_NAME + "-preflight")
app = modal.App(APP_NAME)
HF_CACHE = "/root/.cache/huggingface"
hf_vol = modal.Volume.from_name("hf-cache", create_if_missing=True)
out_vol = modal.Volume.from_name("sparsespec-b", create_if_missing=True)

# Upstream's tested torch/CUDA family. This differs from A's baseline (torch
# 2.14.0+cu130); do not interpret trainer timings as comparable until addressed.
# No vLLM install: our one-GPU engine does not use tensor-parallel all-reduce.
gpu_image = (
    modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu22.04", add_python="3.12")
    .apt_install("git", "build-essential", "ninja-build", "curl")
    .uv_pip_install(
        "torch==2.8.0", "transformers==5.20.2", "datasets==5.2.0",
        "math-verify[antlr4_13_2]==0.9.0", "wandb==0.31.2",
        "numpy==2.2.6", "numba==0.61.2", "safetensors==0.8.0",
        "cmake==3.31.6", "setuptools==80.9.0", "wheel==0.45.1",
        "packaging==25.0", "jinja2==3.1.6", "tabulate==0.9.0",
    )
    .env({
        "PYTHONPATH": "/opt/SparseSpec", "INSTALL_PREFIX": "/opt/raft",
        "TORCH_CUDA_ARCH_LIST": "9.0", "MAX_JOBS": "4",
        "CMAKE_BUILD_PARALLEL_LEVEL": "4", "TOKENIZERS_PARALLELISM": "false",
        "PYTHONUNBUFFERED": "1", "WANDB_MODE": "disabled",
        "LD_LIBRARY_PATH": "/opt/raft/lib:/opt/raft/lib64:/usr/local/cuda/lib64:/usr/local/nvidia/lib:/usr/local/nvidia/lib64",
    })
    .add_local_python_source("ssgrpo", copy=True)
    .run_function(prepare_source, cpu=4, memory=8192, timeout=1200)
    .run_function(build_dependencies, cpu=4, memory=8192, timeout=2400)
)


@connectivity_app.function(image=preflight_image, cpu=0.25, memory=256, timeout=120, scaledown_window=2, max_containers=1)
def preflight() -> dict:
    """Check remote execution, package imports, and all public checkpoint configs."""
    import platform
    from urllib.request import urlopen

    from ssgrpo import config as C
    from ssgrpo.results import BASELINE_STEPS, checkpoint

    configs = []
    for step in BASELINE_STEPS:
        spec = checkpoint(step)
        url = f"https://huggingface.co/{spec['model']}/resolve/{spec['revision']}/config.json"
        with urlopen(url, timeout=20) as response:
            config = json.load(response)
        if config.get("model_type") != "qwen3":
            raise RuntimeError(f"Unexpected checkpoint architecture at step {step}: {config.get('model_type')}")
        configs.append({"step": step, **spec, "model_type": config["model_type"]})
    return {
        "status": "ok",
        "python": platform.python_version(),
        "model": C.MODEL_ID,
        "gpu_requested": False,
        "checkpoints": configs,
    }


@connectivity_app.local_entrypoint()
def check_connectivity():
    print(json.dumps(preflight.remote(), indent=2))


@app.local_entrypoint()
def main():
    print(json.dumps(gpu_probe.remote(), indent=2))


@app.function(image=gpu_image, gpu="H100!", cpu=4, memory=8192,
              timeout=900, scaledown_window=2, max_containers=1, retries=0)
def gpu_probe() -> dict:
    """Compile custom top-k and test sampling kernels; no model weights loaded."""
    from ssgrpo.engine.sparsespec_probe import probe

    return probe()


def _warmup_image():
    try:
        warmup()
    finally:
        hf_vol.commit()


# Bake JIT caches on a real H100. Model weights stay on the HF cache Volume,
# rather than being copied into the image. Keep warmup outside timed rollouts.
engine_image = (
    gpu_image.run_function(_warmup_image, gpu="H100!", cpu=4, memory=32768,
                           timeout=1200, volumes={HF_CACHE: hf_vol})
    .add_local_dir("data", "/root/data")
)
engine_app = modal.App(APP_NAME + "-engine")


@engine_app.function(image=engine_image, gpu="H100!", cpu=4, memory=32768,
                     timeout=1800, scaledown_window=2, max_containers=1, retries=0,
                     volumes={HF_CACHE: hf_vol, "/vol": out_vol})
def wrapper_smoke(run: str, git_sha: str) -> dict:
    from ssgrpo.engine.sparsespec_validation import validate_wrapper

    def persist():
        out_vol.commit()
        hf_vol.commit()

    return validate_wrapper(f"/vol/results/{run}", git_sha, persist)


@engine_app.local_entrypoint()
def smoke(run: str = "sparsespec-wrapper-smoke-v1"):
    """Spawn a bounded check; run with --detach so closing the client is safe."""
    sha = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    call = wrapper_smoke.spawn(run, sha)
    print(f"Spawned {call.object_id}; results: sparsespec-b/results/{run}")


# Optional reuse of a verified image in this workspace avoids rebuilding JIT
# kernels for a read-only diagnostic. Without it, build the portable image above.
DIAGNOSTIC_BASE = os.environ.get("SPARSESPEC_DIAGNOSTIC_IMAGE", "")
diagnostic_image = (
    modal.Image.from_id(DIAGNOSTIC_BASE).add_local_python_source("ssgrpo").add_local_dir("data", "/root/data")
    if DIAGNOSTIC_BASE else engine_image
)
diagnostic_app = modal.App(APP_NAME + "-numerics")


@diagnostic_app.function(image=diagnostic_image, gpu="H100!", cpu=4, memory=32768,
                         timeout=900, scaledown_window=2, max_containers=1, retries=0,
                         volumes={HF_CACHE: hf_vol, "/vol": out_vol})
def numerical_diagnostic(run: str, git_sha: str, image_id: str) -> dict:
    from ssgrpo.engine.sparsespec_numerics import diagnose

    def persist():
        out_vol.commit()
        hf_vol.commit()

    return diagnose(f"/vol/results/{run}", git_sha, image_id, persist)


@diagnostic_app.local_entrypoint()
def numerics(run: str = "sparsespec-numerics-v1"):
    sha = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    call = numerical_diagnostic.spawn(run, sha, DIAGNOSTIC_BASE or "portable engine image")
    print(f"Spawned {call.object_id}; results: sparsespec-b/results/{run}")


@diagnostic_app.function(image=diagnostic_image, gpu="H100!", cpu=4, memory=32768,
                         timeout=900, scaledown_window=2, max_containers=1, retries=0,
                         volumes={HF_CACHE: hf_vol, "/vol": out_vol})
def verify_diagnostic(run: str, git_sha: str, image_id: str) -> dict:
    from ssgrpo.engine.sparsespec_verify_diagnostic import diagnose_verify

    def persist():
        out_vol.commit()
        hf_vol.commit()

    return diagnose_verify(f"/vol/results/{run}", git_sha, image_id, persist)


@diagnostic_app.local_entrypoint()
def verify(run: str = "sparsespec-verify-v1"):
    sha = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    call = verify_diagnostic.spawn(run, sha, DIAGNOSTIC_BASE or "portable engine image")
    print(f"Spawned {call.object_id}; results: sparsespec-b/results/{run}")


@diagnostic_app.function(
    image=diagnostic_image.add_local_dir("results/baseline-vllm-seed0/drift", "/root/baseline-drift"),
    gpu="H100!", cpu=4, memory=32768, timeout=900, scaledown_window=2, max_containers=1, retries=0,
    volumes={HF_CACHE: hf_vol, "/vol": out_vol})
def response_calibration(run: str, git_sha: str, image_id: str) -> dict:
    from ssgrpo.engine.sparsespec_calibration import calibrate

    def persist():
        out_vol.commit()
        hf_vol.commit()

    return calibrate(f"/vol/results/{run}", git_sha, image_id, persist)


@diagnostic_app.local_entrypoint()
def calibrate(run: str = "sparsespec-calibration-v1"):
    sha = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    call = response_calibration.spawn(run, sha, DIAGNOSTIC_BASE or "portable engine image")
    print(f"Spawned {call.object_id}; results: sparsespec-b/results/{run}")


@diagnostic_app.function(image=diagnostic_image, gpu="H100!", cpu=4, memory=32768,
                         timeout=900, scaledown_window=2, max_containers=1, retries=0,
                         volumes={HF_CACHE: hf_vol, "/vol": out_vol})
def pressure_diagnostic(run: str, git_sha: str, image_id: str) -> dict:
    from ssgrpo.engine.sparsespec_pressure import pressure

    def persist():
        out_vol.commit()
        hf_vol.commit()

    return pressure(f"/vol/results/{run}", git_sha, image_id, persist)


@diagnostic_app.local_entrypoint()
def pressure(run: str = "sparsespec-pressure-v1"):
    sha = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    call = pressure_diagnostic.spawn(run, sha, DIAGNOSTIC_BASE or "portable engine image")
    print(f"Spawned {call.object_id}; results: sparsespec-b/results/{run}")


@diagnostic_app.function(
    image=diagnostic_image.add_local_dir("results/baseline-vllm-seed0/drift", "/root/baseline-drift"),
    gpu="H100!", cpu=4, memory=32768, timeout=900, scaledown_window=2, max_containers=1, retries=0,
    volumes={HF_CACHE: hf_vol, "/vol": out_vol})
def matched_diagnostic(run: str, git_sha: str, image_id: str) -> dict:
    from ssgrpo.engine.sparsespec_matched_reference import diagnose

    def persist():
        out_vol.commit()
        hf_vol.commit()

    return diagnose(f"/vol/results/{run}", git_sha, image_id, persist)


@diagnostic_app.local_entrypoint()
def matched(run: str = "sparsespec-matched-v1"):
    sha = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    call = matched_diagnostic.spawn(run, sha, DIAGNOSTIC_BASE or "portable engine image")
    print(f"Spawned {call.object_id}; results: sparsespec-b/results/{run}")


@diagnostic_app.function(image=diagnostic_image, gpu="H100!:2", cpu=4, memory=65536,
                         timeout=900, scaledown_window=2, max_containers=1, retries=0,
                         volumes={HF_CACHE: hf_vol, "/vol": out_vol})
def loop_sync_diagnostic(run: str, git_sha: str, image_id: str) -> dict:
    """Public checkpoints only; no secrets. One artificial update, no GRPO rollouts."""
    from ssgrpo.engine.sparsespec_loop_validation import validate_loop

    def persist():
        out_vol.commit()
        hf_vol.commit()

    return validate_loop(f"/vol/results/{run}", git_sha, image_id, persist)


@diagnostic_app.local_entrypoint()
def loop_sync(run: str = "sparsespec-loop-sync-v1"):
    sha = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    call = loop_sync_diagnostic.spawn(run, sha, DIAGNOSTIC_BASE or "portable engine image")
    print(f"Spawned {call.object_id}; results: sparsespec-b/results/{run}")


@diagnostic_app.function(
    image=diagnostic_image.add_local_file("results/rq1-vllm/meta.json", "/root/vllm-step1-meta.json"),
    gpu="H100!", cpu=4, memory=65536, timeout=7200, scaledown_window=2, max_containers=1, retries=0,
    volumes={HF_CACHE: hf_vol, "/vol": out_vol})
def sanity_batch(run: str, git_sha: str, image_id: str) -> dict:
    """Full 16×8, 16K-cap sanity on one H100. Public checkpoints; no secrets."""
    from ssgrpo.engine.sparsespec_sanity import run_sanity

    def persist():
        out_vol.commit()
        hf_vol.commit()

    return run_sanity(f"/vol/results/{run}", git_sha, image_id, "/root/vllm-step1-meta.json", persist, legacy=True)


@diagnostic_app.local_entrypoint()
def sanity(run: str = "sparsespec-sanity-seed0-v1"):
    sha = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    call = sanity_batch.spawn(run, sha, DIAGNOSTIC_BASE or "portable engine image")
    print(f"Spawned {call.object_id}; results: sparsespec-b/results/{run}")


@diagnostic_app.function(
    image=diagnostic_image.add_local_dir("results/sparsespec-sanity-seed0-v1", "/root/sanity-evidence")
                          .add_local_dir("results/rq1-vllm", "/root/vllm-evidence"),
    gpu="H100!", cpu=4, memory=65536, timeout=900, scaledown_window=2, max_containers=1, retries=0,
    volumes={HF_CACHE: hf_vol, "/vol": out_vol})
def runtime_profile(run: str, git_sha: str, image_id: str) -> dict:
    """One disposable worker, <=600 s of partial generation. No secrets."""
    from ssgrpo.engine.sparsespec_profile import investigate

    def persist():
        out_vol.commit()
        hf_vol.commit()

    return investigate(f"/vol/results/{run}", git_sha, image_id, persist)


@diagnostic_app.local_entrypoint()
def profile(run: str = "sparsespec-profile-v1"):
    sha = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    call = runtime_profile.spawn(run, sha, DIAGNOSTIC_BASE or "portable engine image")
    print(f"Spawned {call.object_id}; results: sparsespec-b/results/{run}")


@diagnostic_app.function(
    image=diagnostic_image.add_local_dir("results/sparsespec-sanity-seed0-v2", "/root/capacity-inputs"),
    gpu="H100!", cpu=4, memory=131072, timeout=2400, scaledown_window=2, max_containers=1, retries=0,
    volumes={HF_CACHE: hf_vol, "/vol": out_vol})
def capacity_comparison(run: str, git_sha: str, image_id: str) -> dict:
    """B-only ABBA diagnostic; same host budget for both capacities. No secrets."""
    from ssgrpo.engine.sparsespec_capacity import run_capacity

    def persist():
        out_vol.commit()
        hf_vol.commit()

    return run_capacity(f"/vol/results/{run}", git_sha, image_id, persist)


@diagnostic_app.local_entrypoint()
def capacity(run: str = "sparsespec-capacity-v1"):
    sha = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    call = capacity_comparison.spawn(run, sha, DIAGNOSTIC_BASE or "portable engine image")
    print(f"Spawned {call.object_id}; results: sparsespec-b/results/{run}")


@diagnostic_app.function(
    image=diagnostic_image.add_local_file("results/rq1-vllm/meta.json", "/root/vllm-step1-meta.json"),
    gpu="H100!", cpu=4, memory=131072, timeout=2400, scaledown_window=2, max_containers=1, retries=0,
    volumes={HF_CACHE: hf_vol, "/vol": out_vol})
def capacity_sanity_batch(run: str, git_sha: str, image_id: str) -> dict:
    """Complete 16×8 sanity at the screened capacity. Public HF; no secrets."""
    from ssgrpo.engine.sparsespec_sanity import run_sanity

    def persist():
        out_vol.commit()
        hf_vol.commit()

    return run_sanity(f"/vol/results/{run}", git_sha, image_id, "/root/vllm-step1-meta.json", persist,
                      kv_capacity=245760, legacy=True, entrypoint="capacity_sanity")


@diagnostic_app.local_entrypoint()
def capacity_sanity(run: str = "sparsespec-sanity-kv245760-v1"):
    sha = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    call = capacity_sanity_batch.spawn(run, sha, DIAGNOSTIC_BASE or "portable engine image")
    print(f"Spawned {call.object_id}; results: sparsespec-b/results/{run}")


@diagnostic_app.function(
    image=diagnostic_image.add_local_file("results/rq1-vllm/meta.json", "/root/vllm-step1-meta.json"),
    gpu="H100!", cpu=4, memory=65536, timeout=3000, scaledown_window=2, max_containers=1, retries=0,
    volumes={HF_CACHE: hf_vol, "/vol": out_vol})
def full_cache_sanity_batch(run: str, git_sha: str, image_id: str) -> dict:
    """Speculation-off control in the adapter-4 mode: same 16×8 batch, resources and settings as the v2 sanity."""
    from ssgrpo.engine.sparsespec_sanity import run_sanity

    def persist():
        out_vol.commit()
        hf_vol.commit()

    return run_sanity(f"/vol/results/{run}", git_sha, image_id, "/root/vllm-step1-meta.json", persist,
                      kv_cache="full", legacy=True, entrypoint="full_sanity")


@diagnostic_app.local_entrypoint()
def full_sanity(run: str = "sparsespec-sanity-full-v1"):
    sha = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    call = full_cache_sanity_batch.spawn(run, sha, DIAGNOSTIC_BASE or "portable engine image")
    print(f"Spawned {call.object_id}; results: sparsespec-b/results/{run}")


# Upstream sizes its KV pool as 0.88 of the GPU and pins 1.5x that on the host
# (about 100 GiB for an H100). Earlier runs' RSS grew ~1.7 GiB per GiB of host pool,
# projecting to roughly 195 GiB here, hence the host RAM request. cpu=8 matches C's vLLM jobs.
@diagnostic_app.function(
    image=diagnostic_image.add_local_dir("results/sparsespec-sanity-seed0-v2", "/root/reference-inputs"),
    gpu="H100!", cpu=8, memory=212992, timeout=7000, scaledown_window=2, max_containers=1, retries=0,
    volumes={HF_CACHE: hf_vol, "/vol": out_vol})
def upstream_reference_run(run: str, git_sha: str, image_id: str) -> dict:
    """Upstream's own entry point, four arms, each bounded to 25 min. Public HF; no secrets."""
    from ssgrpo.engine.sparsespec_upstream_reference import run_upstream_reference

    def persist():
        out_vol.commit()
        hf_vol.commit()

    return run_upstream_reference(f"/vol/results/{run}", git_sha, image_id, persist)


@diagnostic_app.local_entrypoint()
def upstream_reference(run: str = "sparsespec-upstream-ref-v1"):
    sha = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    call = upstream_reference_run.spawn(run, sha, DIAGNOSTIC_BASE or "portable engine image")
    print(f"Spawned {call.object_id}; results: sparsespec-b/results/{run}")


@diagnostic_app.function(image=diagnostic_image, gpu="H100!", cpu=8, memory=65536,
                         timeout=2400, scaledown_window=2, max_containers=1, retries=0,
                         volumes={HF_CACHE: hf_vol, "/vol": out_vol})
def fast_mode_validation(run: str, git_sha: str, image_id: str, freshness_only: bool = False) -> dict:
    """Graphs + async + parking + in-place sync checks on small pools. Public HF; no secrets."""
    from ssgrpo.engine.sparsespec_fastmode import run_fast_validation

    def persist():
        out_vol.commit()
        hf_vol.commit()

    scope = {"modes": ("sparse",), "config_names": ("fast",)} if freshness_only else {}
    return run_fast_validation(f"/vol/results/{run}", git_sha, image_id, persist, **scope)


@diagnostic_app.local_entrypoint()
def fast_validation(run: str = "sparsespec-fastmode-v1", freshness_only: bool = False):
    sha = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    call = fast_mode_validation.spawn(run, sha, DIAGNOSTIC_BASE or "portable engine image", freshness_only)
    print(f"Spawned {call.object_id}; results: sparsespec-b/results/{run}")


# The default 524,288-token pool is 56 GiB on the GPU; upstream pins 1.5x that on the host,
# which the pinned allocator rounds up to 128 GiB (about 160 GiB RSS). cpu=8 matches C's vLLM jobs.
@diagnostic_app.function(
    image=diagnostic_image.add_local_file("results/rq1-vllm/meta.json", "/root/vllm-step1-meta.json"),
    gpu="H100!", cpu=8, memory=184320, timeout=3000, scaledown_window=2, max_containers=1, retries=0,
    volumes={HF_CACHE: hf_vol, "/vol": out_vol})
def fast_sanity_batch(run: str, git_sha: str, image_id: str, kv_cache: str = "sparse") -> dict:
    """Full 16×8 first training batch at the engine's default (baseline-matched) settings."""
    from ssgrpo.engine.sparsespec_sanity import run_sanity

    def persist():
        out_vol.commit()
        hf_vol.commit()

    return run_sanity(f"/vol/results/{run}", git_sha, image_id, "/root/vllm-step1-meta.json", persist,
                      kv_cache=None if kv_cache == "sparse" else kv_cache, entrypoint="fast_sanity")


@diagnostic_app.local_entrypoint()
def fast_sanity(run: str = "sparsespec-sanity-fast-v1", kv_cache: str = "sparse"):
    sha = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    call = fast_sanity_batch.spawn(run, sha, DIAGNOSTIC_BASE or "portable engine image", kv_cache)
    print(f"Spawned {call.object_id}; results: sparsespec-b/results/{run}")


@diagnostic_app.function(image=diagnostic_image, gpu="H100!", cpu=8, memory=65536,
                         timeout=1200, scaledown_window=2, max_containers=1, retries=0,
                         volumes={HF_CACHE: hf_vol, "/vol": out_vol})
def graph_sync_validation(run: str, git_sha: str, image_id: str) -> dict:
    """Logits through kept CUDA graphs after an in-place sync to step 100. Public HF; no secrets."""
    from ssgrpo.engine.sparsespec_fastmode import run_graph_sync

    def persist():
        out_vol.commit()
        hf_vol.commit()

    return run_graph_sync(f"/vol/results/{run}", git_sha, image_id, persist)


@diagnostic_app.local_entrypoint()
def graph_sync(run: str = "sparsespec-graph-sync-v1"):
    sha = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    call = graph_sync_validation.spawn(run, sha, DIAGNOSTIC_BASE or "portable engine image")
    print(f"Spawned {call.object_id}; results: sparsespec-b/results/{run}")


# ============================================================================ research jobs
# The SparseSpec side of RQ1/RQ2/RQ4 on C's harness, and the RQ3 training arm on A's loop.
# Public checkpoints only; no secrets. Outputs: Volume sparsespec-b, results/<run>/ and runs/<run>/.
research_app = modal.App(APP_NAME + "-research")


def _persist():
    out_vol.commit()
    hf_vol.commit()


@research_app.function(image=diagnostic_image, gpu="H100!", cpu=8, memory=184320, timeout=3 * 3600,
                       scaledown_window=2, retries=0, volumes={HF_CACHE: hf_vol, "/vol": out_vol})
def research_generate(jobs: list[dict], git_sha: str, command: str, image_id: str) -> dict:
    """Run GenJobs with the SparseSpec factory. Resumable: finished labels are skipped."""
    from ssgrpo.bench.jobs import GenJob, run_gen_jobs
    from ssgrpo.engine.sparsespec_build import PATCH_VERSION, SPARSESPEC_COMMIT
    from ssgrpo.engine.sparsespec_research import FACTORY
    from ssgrpo.grpo_loop import env_info, jsonable

    out_vol.reload()
    env = {**env_info((), "H100!", git_sha), "command": command, "base_image": image_id,
           "sparsespec_commit": SPARSESPEC_COMMIT, "sparsespec_patch": PATCH_VERSION}
    return jsonable(run_gen_jobs([GenJob(**j) for j in jobs], "/vol/results", factory=FACTORY,
                                 commit=_persist, env=env, reward_workers=8))


def _research_image(portable: bool) -> str:
    """Research jobs must say which image they ran on; a silent rebuild is not the validated one."""
    if not DIAGNOSTIC_BASE and not portable:
        raise SystemExit("Set SPARSESPEC_DIAGNOSTIC_IMAGE to the validated image id, or pass --portable "
                         "to build and use the portable image defined in this file.")
    return DIAGNOSTIC_BASE or "portable engine image"


@research_app.local_entrypoint()
def research(preset: str, portable: bool = False):
    from dataclasses import asdict

    from ssgrpo.engine.sparsespec_research import presets

    image = _research_image(portable)
    jobs = presets()[preset]
    sha = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    command = (f"SPARSESPEC_DIAGNOSTIC_IMAGE={DIAGNOSTIC_BASE} " if DIAGNOSTIC_BASE else "") + \
        f"modal run --detach modal_app/sparsespec.py::research --preset {preset}" + (" --portable" if portable else "")
    call = research_generate.spawn([asdict(j) for j in jobs], sha, command, image)
    print(f"Spawned {call.object_id}; results: sparsespec-b/results/{jobs[0].run}")


# Engine on GPU 0 (about 160 GiB host RSS for its pinned offload pool), trainer on GPU 1.
@research_app.function(image=diagnostic_image, gpu="H100!:2", cpu=16, memory=229376, timeout=4 * 3600,
                       scaledown_window=2, retries=modal.Retries(initial_delay=0.0, max_retries=2),
                       single_use_containers=True, volumes={HF_CACHE: hf_vol, "/vol": out_vol})
def research_train(run: str, steps: int, git_sha: str, sync_test: bool = False, resume_every: int = 10,
                   kv_cache: str = "sparse") -> dict:
    """RQ3 arm: A's unchanged run_grpo with the SparseSpec engine, seed 0, no exports or W&B."""
    from pathlib import Path

    os.environ["GIT_SHA"] = git_sha
    from ssgrpo import config as C
    from ssgrpo.config import TrainConfig
    from ssgrpo.engine.sparsespec_research import FACTORY
    from ssgrpo.engine.sparsespec_validation import SMOKE_KWARGS
    from ssgrpo.grpo_loop import LoopConfig, jsonable, run_grpo

    engine_kwargs = {"max_num_seqs": C.ROLLOUTS_PER_STEP, "weight_sync": "inplace"}
    if kv_cache != "sparse":
        engine_kwargs["kv_cache"] = kv_cache
    cfg = LoopConfig(
        run=run, run_dir=Path("/vol/runs") / run,
        train=TrainConfig(steps=steps, seed=0, resume_every=resume_every, export_steps=()),
        engine_factory=FACTORY, engine_kwargs=engine_kwargs, use_wandb=False,
        sync_test=sync_test, sync_test_cold_kwargs=dict(SMOKE_KWARGS),  # the cold engine shares GPU 1 with the trainer
        env_modules=("torch",), gpu_pin="H100!:2", git_sha=git_sha)
    return jsonable(run_grpo(cfg, commit=_persist, reload=out_vol.reload))


@research_app.local_entrypoint()
def train(run: str = "sparsespec-seed0", steps: int = 30, sync_test: bool = False, resume_every: int = 10,
          kv_cache: str = "sparse", portable: bool = False):
    """sync_test applies an artificial lr=1e-5 update that is not undone: smoke runs only."""
    _research_image(portable)
    if sync_test and steps > 2:
        raise SystemExit("--sync-test changes the weights before step 1; use it only on a smoke run")
    sha = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    call = research_train.spawn(run, steps, sha, sync_test, resume_every, kv_cache)
    print(f"Spawned {call.object_id}; outputs: sparsespec-b/runs/{run}")


# Two full 128-request rollouts plus scoring; the default pool pins 128 GiB on the host.
@diagnostic_app.function(
    image=diagnostic_image.add_local_dir("results/sparsespec-sanity-seed0-v2", "/root/reference-inputs"),
    gpu="H100!", cpu=8, memory=184320, timeout=3000, scaledown_window=2, max_containers=1, retries=0,
    volumes={HF_CACHE: hf_vol, "/vol": out_vol})
def scale_pressure_validation(run: str, git_sha: str, image_id: str) -> dict:
    """Parking under async scheduling at the training batch size. Public HF; no secrets."""
    from ssgrpo.engine.sparsespec_fastmode import run_scale_pressure

    def persist():
        out_vol.commit()
        hf_vol.commit()

    return run_scale_pressure(f"/vol/results/{run}", git_sha, image_id, persist)


@diagnostic_app.local_entrypoint()
def scale_pressure(run: str = "sparsespec-scale-pressure-v1"):
    sha = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    call = scale_pressure_validation.spawn(run, sha, DIAGNOSTIC_BASE or "portable engine image")
    print(f"Spawned {call.object_id}; results: sparsespec-b/results/{run}")


@diagnostic_app.function(image=diagnostic_image, gpu="H100!", cpu=8, memory=65536,
                         timeout=1200, scaledown_window=2, max_containers=1, retries=0,
                         volumes={HF_CACHE: hf_vol, "/vol": out_vol})
def temperature_validation(run: str, git_sha: str, image_id: str) -> dict:
    """Same prompts at three temperatures, each response scored at T=1. Public HF; no secrets."""
    from ssgrpo.engine.sparsespec_fastmode import run_temperature_check

    def persist():
        out_vol.commit()
        hf_vol.commit()

    return run_temperature_check(f"/vol/results/{run}", git_sha, image_id, persist)


@diagnostic_app.local_entrypoint()
def temperature_check(run: str = "sparsespec-temperature-v1"):
    sha = subprocess.run(["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    call = temperature_validation.spawn(run, sha, DIAGNOSTIC_BASE or "portable engine image")
    print(f"Spawned {call.object_id}; results: sparsespec-b/results/{run}")
