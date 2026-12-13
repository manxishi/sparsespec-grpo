"""Bounded instrumentation of B's unchanged engine; never a research benchmark.

The worker deliberately interrupts a batch at a completed scheduler iteration.
It is then discarded. Partial outputs must not be treated as a sample set.
"""

from __future__ import annotations

import cProfile
import functools
import json
import pstats
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

from ssgrpo import config as C
from ssgrpo.engine.sparsespec_engine import SparseSpecEngine


class ProfileLimit(Exception):
    """Expected stop after a complete iteration, not an engine correctness pass."""


class StageTimers:
    """Inclusive host wall times. Nested entries must not be added together."""

    def __init__(self, clock=time.perf_counter):
        self.clock = clock
        self.stages = {}

    @contextmanager
    def patch(self, owner, name, label):
        original = getattr(owner, name)
        owned = name in vars(owner)

        @functools.wraps(original)
        def timed(*args, **kwargs):
            started = self.clock()
            try:
                return original(*args, **kwargs)
            finally:
                elapsed = self.clock() - started
                stats = self.stages.setdefault(label, {"calls": 0, "wall_s": 0.0, "max_s": 0.0})
                stats["calls"] += 1
                stats["wall_s"] += elapsed
                stats["max_s"] = max(stats["max_s"], elapsed)

        setattr(owner, name, timed)
        try:
            yield
        finally:
            if owned:
                setattr(owner, name, original)
            else:
                delattr(owner, name)


def log_intervals(rows: list[dict]) -> dict:
    """Describe saved loop costs without confusing unfinished with resident count."""
    if not rows:
        raise ValueError("No engine log rows")
    previous = rows[0]["t_start"]
    intervals = []
    for expected, row in enumerate(rows):
        elapsed = row["t"] - previous
        if row["i"] != expected or elapsed < 0:
            raise ValueError("Engine logs must have contiguous indices and monotone times")
        intervals.append((elapsed, row["i"], row["active_seqs"], row["tokens_emitted"]))
        previous = row["t"]
    times = sorted(x[0] for x in intervals)
    wall = sum(times)
    return {"iterations": len(rows), "logged_wall_s": wall,
            "mean_iteration_ms": wall * 1000 / len(rows),
            "p50_iteration_ms": times[len(times) // 2] * 1000,
            "p99_iteration_ms": times[min(len(times) - 1, int(len(times) * .99))] * 1000,
            "intervals_over_1s": sum(dt > 1.0 for dt in times),
            "wall_in_intervals_over_1s": sum(dt for dt in times if dt > 1.0),
            "top10_interval_wall_s": sum(x[0] for x in sorted(intervals, reverse=True)[:10]),
            "top10_intervals": [{"wall_s": dt, "i": i, "unfinished": a, "emitted": e}
                                for dt, i, a, e in sorted(intervals, reverse=True)[:10]],
            "output_tokens": sum(row["tokens_emitted"] for row in rows),
            "warning": "active_seqs counts all unfinished requests, including pending and parked."}


def profile_table(profile) -> list[dict]:
    stats = pstats.Stats(profile)
    rows = [{"file": key[0], "line": key[1], "function": key[2],
             "primitive_calls": val[0], "calls": val[1], "self_s": val[2], "cumulative_s": val[3]}
            for key, val in stats.stats.items()]
    return sorted(rows, key=lambda row: row["cumulative_s"], reverse=True)[:40]


class ProfiledSparseSpecEngine(SparseSpecEngine):
    """Diagnostic factory used in a disposable EngineClient worker only."""

    def profile_batch(self, prompts, n, temperature, max_tokens, *, max_steps=30000, max_wall_s=600):
        from contextlib import ExitStack

        import torch
        from serve.model.graph_model import CUDAGraphModelWrapper
        from serve.sampling.rejection_sampler import RejectionSampler
        from serve.sampling.sampler import Sampler
        from serve.scheduler.spec_scheduler import SpecScheduler

        from ssgrpo.engine.sparsespec_engine import _TrackingScheduler
        from ssgrpo.engine.sparsespec_memory import _BoundedAdmission

        if not 1 <= max_steps <= 30000 or not 0 < max_wall_s <= 600:
            raise ValueError("Profile bounds exceeded")
        timers = StageTimers()
        rows, scheduler_ref, cpu_windows = [], [], []
        active_cpu = None
        trace = None
        trace_report = None
        start = time.perf_counter()
        last = start
        original_log = _TrackingScheduler.log_performance_metrics
        stopped, completed_batch = False, False

        def log_iteration(scheduler, elapsed):
            nonlocal last, active_cpu, trace, trace_report
            original_log(scheduler, elapsed)
            now = time.perf_counter()
            index = len(rows)
            if not scheduler_ref:
                scheduler_ref.append(scheduler)
            log = scheduler.logs[-1]
            resident = scheduler.active_requests
            rows.append({"i": index, "wall_s": now - last,
                         "unfinished": scheduler._unfinished, "resident": len(resident),
                         "parked": len(scheduler.offload_requests),
                         "resident_kv": sum(r.len_kv_cache for r in resident),
                         "free_gpu": scheduler.kv_pool.num_free_pages,
                         "emitted": log.tokens_emitted, "accepted": log.tokens_accepted,
                         "drafted": log.tokens_drafted,
                         "admission": dict(scheduler.admission_stats)})
            last = now
            # Small cProfile windows expose CPU call paths without profiling
            # the entire job. Timings in these windows include profiler overhead.
            if active_cpu is not None and index >= active_cpu[1] + 64:
                active_cpu[2].disable()
                cpu_windows.append({"kind": active_cpu[0], "first_i": active_cpu[1],
                                    "last_i": index, "functions": profile_table(active_cpu[2])})
                active_cpu = None
            seen = {window["kind"] for window in cpu_windows}
            if active_cpu is None:
                kind = ("early" if index == 256 else
                        "after_offload" if scheduler.admission_stats["offload_pages"] > 0
                        and "after_offload" not in seen else None)
                if kind:
                    active_cpu = (kind, index, cProfile.Profile())
                    active_cpu[2].enable()
            # One short CPU+CUDA trace, using the pinned upstream profiler API.
            # Export is outside generation; no shapes, stacks or memory snapshots.
            if index == 512:
                trace = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                          torch.profiler.ProfilerActivity.CUDA])
                trace.start()
            if index == 528 and trace is not None:
                trace.stop()
                trace_report = trace.key_averages().table(sort_by="self_cpu_time_total", row_limit=40)
            if len(rows) >= max_steps or now - start >= max_wall_s:
                raise ProfileLimit("Diagnostic iteration/time bound reached")

        # Patched methods and the callback are restored on every exit. This
        # process has no other engine or concurrent generate call.
        with ExitStack() as stack:
            for owner, method, label in (
                (_BoundedAdmission, "admit_requests", "admission_inclusive"),
                (_BoundedAdmission, "_offload_chunk", "offload_in_admission"),
                (_BoundedAdmission, "_restore_all", "restore_in_admission"),
                (type(self._pool), "free_page_cpu", "free_host_page_in_restore"),
                (SpecScheduler, "prepare_forward_inputs", "prepare_inputs"),
                (CUDAGraphModelWrapper, "register_input", "register_attention_metadata"),
                (CUDAGraphModelWrapper, "__call__", "model_submit"),
                (Sampler, "forward", "sample_submit"),
                (_TrackingScheduler, "update_requests", "update_requests_and_wait"),
                (RejectionSampler, "forward", "rejection_in_update"),
            ):
                stack.enter_context(timers.patch(owner, method, label))
            _TrackingScheduler.log_performance_metrics = log_iteration
            try:
                self.generate(prompts, n, temperature, max_tokens)
                completed_batch = True
            except ProfileLimit:
                stopped = True
            finally:
                _TrackingScheduler.log_performance_metrics = original_log
                if active_cpu is not None:
                    active_cpu[2].disable()
                    cpu_windows.append({"kind": active_cpu[0], "first_i": active_cpu[1],
                                        "last_i": len(rows) - 1, "functions": profile_table(active_cpu[2])})
                if trace is not None and trace_report is None:
                    trace.stop()
                torch.cuda.synchronize()
        # No further generation: ProfileLimit left live requests/caches behind.
        self._failed = True
        report = {"expected_bound_reached": stopped, "complete_sample_batch": completed_batch,
                  "partial_batch_not_valid_samples": True, "wall_s": time.perf_counter() - start,
                  "iterations": len(rows), "stages": timers.stages, "cpu_windows": cpu_windows,
                  "torch_profile_table": trace_report, "engine_meta": self._metadata(),
                  "warning": "Inclusive host times; GPU work can be charged to a later synchronization. "
                             "cProfile/torch trace windows perturb execution; not a speed benchmark."}
        if scheduler_ref:
            scheduler = scheduler_ref[0]
            report["admission"] = dict(scheduler.admission_stats)
            report["unfinished"] = scheduler._unfinished
            report["partial_counts"] = {"emitted": sum(log.tokens_emitted for log in scheduler.logs),
                                        "accepted": sum(log.tokens_accepted for log in scheduler.logs),
                                        "drafted": sum(log.tokens_drafted for log in scheduler.logs)}
        report["iteration_rows"] = rows
        return report


def investigate(out_dir: str, git_sha: str, image_id: str, commit) -> dict:
    from ssgrpo.bench.jobs import prompts_sha, read_jsonl_gz, save_meta, write_jsonl_gz
    from ssgrpo.engine.worker import EngineClient
    from ssgrpo.grpo_loop import env_info
    from ssgrpo.results import checkpoint

    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=False)
    report = {"status": "running", "kind": "bounded-runtime-profile", "git_sha": git_sha,
              "base_image": image_id, "started": time.time(), "gpu_requested": "H100!",
              "command": f"modal run --detach modal_app/sparsespec.py::profile --run {root.name}",
              "limits": {"max_steps": 30000, "max_wall_s": 600},
              "checkpoint": checkpoint(0), "seed": 0,
              "sampling": {"n": C.SAMPLES_PER_PROMPT, "temperature": C.ROLLOUT_TEMPERATURE,
                           "top_p": C.ROLLOUT_TOP_P, "top_k": C.ROLLOUT_TOP_K,
                           "max_tokens": C.MAX_RESPONSE_TOKENS},
              "interpretation": "Partial batch is deliberately interrupted; no quality or study-speed claim."}
    client = None

    def save():
        save_meta(root, report)
        commit()

    save()
    try:
        for arm, folder in (("sparsespec", "/root/sanity-evidence"), ("vllm", "/root/vllm-evidence")):
            rows = read_jsonl_gz(Path(folder) / "engine_logs" / "train-step1.jsonl.gz")
            report[f"saved_{arm}_intervals"] = log_intervals(rows)
        evidence = Path("/root/sanity-evidence")
        items = json.loads((evidence / "prompts.json").read_text())
        prompts = [item["prompt_ids"] for item in items]
        meta = json.loads((evidence / "meta.json").read_text())
        if len(prompts) != C.PROMPTS_PER_STEP or prompts_sha(prompts) != meta["prompts_sha"]:
            raise RuntimeError("Saved sanity prompts failed identity check")
        report["prompts_sha"] = prompts_sha(prompts)
        report["env"] = env_info((), gpu_pin="H100!", git_sha=git_sha)
        save()
        from ssgrpo.engine.sparsespec_engine import LEGACY_KWARGS

        # The timers below wrap the synchronous eager scheduler; keep the mode they were written for.
        client = EngineClient("ssgrpo.engine.sparsespec_profile:ProfiledSparseSpecEngine", **checkpoint(0),
                              seed=0, max_num_seqs=C.ROLLOUTS_PER_STEP, **LEGACY_KWARGS)
        detail = client.call("profile_batch", prompts, C.SAMPLES_PER_PROMPT,
                             C.ROLLOUT_TEMPERATURE, C.MAX_RESPONSE_TOKENS, **report["limits"])
        write_jsonl_gz(root / "profile_iterations.jsonl.gz", detail.pop("iteration_rows"))
        report["profile"] = detail
        if not detail["iterations"] or not (detail["expected_bound_reached"] or detail["complete_sample_batch"]):
            raise RuntimeError("Profile produced no bounded execution evidence")
        report["status"] = "profiled"
    except Exception:
        report["status"], report["error"] = "failed", traceback.format_exc()
        raise
    finally:
        if client is not None:
            client.close()
        report["finished"] = time.time()
        save()
    return report
