"""Reference speed of upstream SparseSpec's own entry point on the first training batch.

B's adapter runs upstream's scheduler eagerly and synchronously with full-cap KV
reservations. This diagnostic instead calls ``serve.run.run_inference`` from the
pinned source with the settings upstream's scripts use (``PYTHONOPTIMIZE=1``,
GPU-memory-fraction KV pool, offloading admission, CUDA graphs, async CPU), so we
know what speed this build can reach on Qwen3-1.7B before porting anything.

Each arm runs in a fresh subprocess. Hooks only read clocks and counters. Outputs
are NOT research samples: upstream hardcodes seed 330 and has its own EOS/cap
handling (docs/sparsespec/BUILD.md), so quality numbers here are a sanity check.
"""

from __future__ import annotations

import gzip
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

from ssgrpo import config as C

# (label, kv_cache, cuda_graph, async_cpu). The first is upstream's recommended
# configuration; the second is the same engine without speculation; the last two
# separate the effect of async scheduling and of CUDA graphs from memory/admission.
ARMS = (
    {"label": "pillar-graph-async", "kv_cache": "pillar", "cuda_graph": True, "async_cpu": True},
    {"label": "full-graph-async", "kv_cache": "full", "cuda_graph": True, "async_cpu": True},
    {"label": "pillar-graph-sync", "kv_cache": "pillar", "cuda_graph": True, "async_cpu": False},
    # The adapter's own mode. Last because it may reach the time limit; progress.json survives.
    {"label": "pillar-eager-sync", "kv_cache": "pillar", "cuda_graph": False, "async_cpu": False},
)
# scripts/eval_specgen.sh for Qwen3-1.7B, except temperature (study: 1.0) and
# num_min_budget (128: serve/run.py's default and the adapter's value; the eval
# script uses 192).
UPSTREAM_KWARGS = {
    "model_name": C.MODEL_ID, "max_batch_size": C.ROLLOUTS_PER_STEP, "tp_ranks": 1,
    "mem_fraction": 0.88, "dtype": "bfloat16", "admit_policy": "offloading",
    "batch_policy": "greedy", "chunk_size": 256, "clip_length": C.MAX_MODEL_LEN,
    "spec_stride": 8, "budget_ratio": 0.05, "num_min_budget": 128,
    "temperature": C.ROLLOUT_TEMPERATURE,
}
ARM_TIMEOUT_S = 1500.0  # whole subprocess: model load, graph capture and generation
PROGRESS_EVERY = 1000


def arm_kwargs(arm: dict) -> dict:
    return {**UPSTREAM_KWARGS, "kv_cache": arm["kv_cache"], "cuda_graph": arm["cuda_graph"],
            "async_cpu": arm["async_cpu"]}


def summarize_arm(raw_lengths: list[int], trimmed: list[tuple[int, str | None]], rewards: list[float],
                  engine_s: float) -> dict:
    """Throughput on upstream's own token count and on the study's EOS/cap rule."""
    if not raw_lengths or len(raw_lengths) != len(trimmed) or len(rewards) != len(trimmed) or engine_s <= 0:
        raise ValueError("Inconsistent arm outputs")
    kept = [n for n, _ in trimmed]
    if any(n < 0 or k > n for n, k in zip(raw_lengths, kept)):
        raise ValueError("Trimmed response is longer than the raw response")
    reasons = [reason for _, reason in trimmed]
    # Upstream's speculative completion check deletes the EOS itself, so a response
    # that ends below the cap without EOS was stopped by upstream, not left unfinished.
    return {"n_samples": len(kept), "engine_s": engine_s,
            "tokens_raw": sum(raw_lengths), "tokens_per_s_raw": sum(raw_lengths) / engine_s,
            "tokens_trimmed": sum(kept), "tokens_per_s_trimmed": sum(kept) / engine_s,
            "len_mean_trimmed": sum(kept) / len(kept),
            "stop_count": reasons.count("stop"), "length_count": reasons.count("length"),
            "eos_stripped_count": reasons.count(None),
            "overshoot_tokens": sum(raw_lengths) - sum(kept),
            "reward_mean": sum(rewards) / len(rewards)}


def summarize_rows(rows: list[list]) -> dict:
    """rows: [t, resident, parked, emitted_or_input_tokens, accepted, drafted] per scheduler iteration."""
    if len(rows) < 2:
        return {"iterations": len(rows)}
    dts = [b[0] - a[0] for a, b in zip(rows, rows[1:])]
    total = sum(dts)
    drafted = sum(r[5] for r in rows)
    ordered = sorted(dts)
    return {"iterations": len(rows), "logged_s": total,
            "mean_iteration_ms": 1000 * total / len(dts),
            "median_iteration_ms": 1000 * ordered[len(ordered) // 2],
            "max_iteration_s": ordered[-1],
            "resident_time_mean": sum(r[1] * dt for r, dt in zip(rows[1:], dts)) / total if total > 0 else None,
            "resident_max": max(r[1] for r in rows), "parked_max": max(r[2] for r in rows),
            "drafted": drafted, "accepted": sum(r[4] for r in rows),
            "acceptance": sum(r[4] for r in rows) / drafted if drafted else None}


def _write_json_gz(path: Path, value) -> None:
    with open(path, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=9, mtime=0) as gz:
        gz.write(json.dumps(value).encode())


def worker(spec_path: str) -> None:
    """Child process: run one upstream arm and write its raw outputs."""
    spec = json.loads(Path(spec_path).read_text())
    out = Path(spec["out"])
    began = time.time()

    from huggingface_hub import hf_hub_download
    from serve.model.config import ModelArgs
    from serve.request.request import Request
    from serve.run import run_inference
    from serve.scheduler.scheduler import BaseScheduler
    from serve.scheduler.spec_scheduler import SpecScheduler
    from serve.utils import global_logging_config

    rows, state = [], {"counts": [0, 0, 0], "tokens_logged": 0}
    base_perf, base_run = BaseScheduler.log_performance_metrics, BaseScheduler.run
    base_throughput, spec_throughput = BaseScheduler.log_throughput_metrics, SpecScheduler.log_throughput_metrics

    def log_base(self, tokens):  # full cache: forward input tokens, prefill included
        state["counts"][0] += int(tokens)
        return base_throughput(self, tokens)

    def log_spec(self, drafted, accepted, emitted):
        state["counts"][0] += int(emitted)
        state["counts"][1] += int(accepted)
        state["counts"][2] += int(drafted)
        return spec_throughput(self, drafted, accepted, emitted)

    def log_perf(self, step_time):
        base_perf(self, step_time)
        tokens, accepted, drafted = state["counts"]
        state["counts"] = [0, 0, 0]
        rows.append([time.time(), len(self.active_requests), len(self.offload_requests), tokens, accepted, drafted])
        state["tokens_logged"] += tokens
        if len(rows) % PROGRESS_EVERY == 0:  # evidence of partial progress if the arm times out
            (out / "progress.json").write_text(json.dumps({
                "iterations": len(rows), "run_s": time.time() - state["run_start"],
                "tokens_logged": state["tokens_logged"], "resident": rows[-1][1], "parked": rows[-1][2]}))

    def run(self, pending):
        state["run_start"] = time.time()
        try:
            return base_run(self, pending)
        finally:
            state["run_end"] = time.time()

    BaseScheduler.log_throughput_metrics, SpecScheduler.log_throughput_metrics = log_base, log_spec
    BaseScheduler.log_performance_metrics, BaseScheduler.run = log_perf, run

    # Compatibility shim, not a scheduling change: with transformers 5, AutoConfig's dict
    # nests rope_theta, which upstream's repo-id branch requires at top level. Resolve a
    # repo id through its raw config.json (the branch the adapter already uses) and keep
    # the repo name, whose "-1.7B" suffix upstream's model-size estimate parses.
    file_from_name = ModelArgs.from_name.__func__

    def from_name(cls, name):
        if os.path.isfile(name):
            return file_from_name(cls, name)
        config = file_from_name(cls, hf_hub_download(name, "config.json"))
        config.model_name = config.model_name.split(":", 1)[0] + ":" + name
        return config

    ModelArgs.from_name = classmethod(from_name)

    global_logging_config()
    requests = [Request(list(prompt), desired_output_length=spec["max_tokens"])
                for prompt in spec["prompts"] for _ in range(spec["n"])]
    try:
        outputs = run_inference(reqs=requests, **spec["kwargs"])
    finally:
        _write_json_gz(out / "rows.json.gz", rows)  # keep the time series even if a late step fails
    _write_json_gz(out / "outputs.json.gz", [{"id": o["id"], "len_input": o["len_input"],
                                              "output_token_ids": o["output_token_ids"]} for o in outputs])
    (out / "result.json").write_text(json.dumps({
        "status": "done", "process_start": began, "run_start": state["run_start"],
        "run_end": state["run_end"], "init_s": state["run_start"] - began,
        "engine_s": state["run_end"] - state["run_start"], "python_optimize": sys.flags.optimize}))
    # Results are on disk. Skip interpreter teardown: unpinning ~100 GiB or a CUDA
    # destructor fault there must not turn a finished arm into a failure or timeout.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


def _log_tail(path: Path, limit: int = 6000) -> str:
    try:
        text = path.read_text(errors="replace")
    except OSError:
        return ""
    return text[-limit:]


def _benchmark_table(log_text: str) -> str | None:
    marker = "Benchmarking Results:"
    if marker not in log_text:
        return None
    return log_text[log_text.rindex(marker):].split("\n\n")[0][:4000]


def run_upstream_reference(out_dir: str, git_sha: str, image_id: str, commit, *, arms=ARMS) -> dict:
    from transformers import AutoTokenizer

    from ssgrpo.bench.jobs import prompts_sha, save_meta
    from ssgrpo.engine.sparsespec_build import PATCH_VERSION, SPARSESPEC_COMMIT
    from ssgrpo.engine.sparsespec_capacity import CapacitySampler, cgroup_memory
    from ssgrpo.engine.sparsespec_engine import trim_response
    from ssgrpo.grpo_loop import env_info
    from ssgrpo.reward import score_batch

    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=False)
    report = {"status": "running", "kind": "upstream-reference-speed", "git_sha": git_sha,
              "base_image": image_id, "started": time.time(), "gpu_requested": "H100!",
              "command": f"modal run --detach modal_app/sparsespec.py::upstream_reference --run {root.name}",
              "upstream": {"commit": SPARSESPEC_COMMIT, "image_patch_version": PATCH_VERSION,
                           "entry": "serve.run.run_inference", "seed": 330, "python_optimize": 1,
                           "compat_shims": ["ModelArgs.from_name reads the repo's raw config.json "
                                            "(transformers 5 nests rope_theta)"]},
              "upstream_kwargs": UPSTREAM_KWARGS, "arm_timeout_s": ARM_TIMEOUT_S,
              "sampling": {"n": C.SAMPLES_PER_PROMPT, "temperature": C.ROLLOUT_TEMPERATURE,
                           "max_tokens": C.MAX_RESPONSE_TOKENS},
              "arms": [],
              "interpretation": "Diagnostic reference speed of unmodified upstream scheduling. Not research "
                                "samples: seed 330, upstream EOS/cap handling, and its own memory budget."}

    def save():
        save_meta(root, report)
        commit()

    save()
    try:
        inputs = Path("/root/reference-inputs")
        items = json.loads((inputs / "prompts.json").read_text())
        reference = json.loads((inputs / "meta.json").read_text())
        prompts = [item["prompt_ids"] for item in items]
        if len(prompts) != C.PROMPTS_PER_STEP or prompts_sha(prompts) != reference["prompts_sha"]:
            raise RuntimeError("Saved first-batch prompt identity changed")
        tok = AutoTokenizer.from_pretrained(C.MODEL_ID)
        eos_ids = {tok.get_vocab()[t] for t in ("<|im_end|>", "<|endoftext|>")}
        report.update(prompts_sha=prompts_sha(prompts), baseline_summary=reference["baseline_summary"],
                      env=env_info((), gpu_pin="H100!", git_sha=git_sha))
        save()
        package_parent = str(Path(__file__).resolve().parents[2])
        env = {**os.environ, "PYTHONOPTIMIZE": "1", "CUDA_VISIBLE_DEVICES": "0",
               "PYTHONPATH": os.pathsep.join([package_parent, os.environ.get("PYTHONPATH", "")]).rstrip(os.pathsep)}
        for arm in arms:
            arm_dir = root / arm["label"]
            arm_dir.mkdir()
            entry = {**arm, "status": "running", "kwargs": arm_kwargs(arm), "cgroup_before": cgroup_memory()}
            report["arms"].append(entry)
            save()
            spec_path = arm_dir / "spec.json"
            spec_path.write_text(json.dumps({"out": str(arm_dir), "prompts": prompts, "n": C.SAMPLES_PER_PROMPT,
                                             "max_tokens": C.MAX_RESPONSE_TOKENS, "kwargs": arm_kwargs(arm)}))
            log_path = arm_dir / "upstream.log"
            print(f"[upstream] starting {arm['label']}", flush=True)
            try:
                with CapacitySampler() as sampler, open(log_path, "w") as log:
                    child = subprocess.Popen([sys.executable, "-m", "ssgrpo.engine.sparsespec_upstream_reference",
                                              str(spec_path)], env=env, cwd=package_parent,
                                             stdout=log, stderr=subprocess.STDOUT)
                    try:
                        code = child.wait(timeout=ARM_TIMEOUT_S)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()
                        code = None
                entry["whole_arm_memory"] = sampler.summary()
                log_text = _log_tail(log_path, 200000)
                with open(log_path, "rb") as plain, gzip.open(arm_dir / "upstream.log.gz", "wb", compresslevel=9) as gz:
                    gz.write(plain.read())
                log_path.unlink()
                entry["benchmark_table"] = _benchmark_table(log_text)
                if not (arm_dir / "result.json").exists():  # the result file, not the exit code, is the evidence
                    entry["status"] = "timeout" if code is None else "failed"
                    entry["returncode"] = code
                    entry["log_tail"] = log_text[-6000:]
                    progress = arm_dir / "progress.json"
                    entry["progress"] = json.loads(progress.read_text()) if progress.exists() else None
                    print(f"[upstream] {arm['label']} {entry['status']}: {entry['progress']}", flush=True)
                    continue
                result = json.loads((arm_dir / "result.json").read_text())
                with gzip.open(arm_dir / "outputs.json.gz", "rt") as fh:
                    outputs = json.load(fh)
                with gzip.open(arm_dir / "rows.json.gz", "rt") as fh:
                    rows = json.load(fh)
                if [o["id"] for o in outputs] != list(range(len(prompts) * C.SAMPLES_PER_PROMPT)):
                    raise RuntimeError("Upstream did not return every request in submission order")
                trimmed_ids = [trim_response(o["output_token_ids"], C.MAX_RESPONSE_TOKENS, eos_ids) for o in outputs]
                texts = [tok.decode(ids, skip_special_tokens=False) for ids, _ in trimmed_ids]
                golds = [item["answer"] for item in items for _ in range(C.SAMPLES_PER_PROMPT)]
                # reason None: upstream ended the response below the cap and deleted its EOS.
                rewards = score_batch([(text, gold, reason or "stop") for text, gold, (_, reason)
                                       in zip(texts, golds, trimmed_ids)], workers=4)
                entry.update(result)
                entry["summary"] = summarize_arm([len(o["output_token_ids"]) for o in outputs],
                                                 [(len(ids), reason) for ids, reason in trimmed_ids],
                                                 rewards, result["engine_s"])
                entry["iterations"] = summarize_rows(rows)
                # Time to the first logged iteration is inside engine_s but outside the
                # iteration summary; it carries any first-use kernel compilation.
                entry["first_iteration_s"] = rows[0][0] - result["run_start"] if rows else None
                entry["measured_gpu_utilization"] = sampler.window_utilization(result["run_start"], result["run_end"])
                with gzip.open(arm_dir / "utilization.json.gz", "wt") as fh:
                    json.dump(sampler.utilization, fh)
                entry["status"] = "done"
                print(f"[upstream] done {arm['label']}: {entry['summary']}", flush=True)
            except Exception:
                entry["status"], entry["error"] = "failed", traceback.format_exc()
                print(f"[upstream] {arm['label']} failed in analysis:\n{entry['error']}", flush=True)
            finally:
                spec_path.unlink(missing_ok=True)  # prompts are already saved with the sanity inputs
                entry["cgroup_after"] = cgroup_memory()
                save()
        report["status"] = "completed" if all(a["status"] == "done" for a in report["arms"]) else "partial"
    except Exception:
        report["status"], report["error"] = "failed", traceback.format_exc()
        raise
    finally:
        report["finished"] = time.time()
        save()
    return report


if __name__ == "__main__":
    worker(sys.argv[1])
