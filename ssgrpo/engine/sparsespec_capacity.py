"""B-only cache-capacity screening; defaults and research settings are unchanged."""

from __future__ import annotations

import json
import time
import traceback
from pathlib import Path

from ssgrpo import config as C
from ssgrpo.bench.memory import MemorySampler
from ssgrpo.engine.sparsespec_engine import SparseSpecEngine
from ssgrpo.engine.sparsespec_profile import ProfileLimit

CAPACITIES = (131072, 245760)
ORDER = (0, 1, 1, 0)  # same GPU/container; balance first/last JIT/order effects
WARMUP_STEPS = 1024
MEASURE_S = 240.0
MAX_PROBE_S = 360.0


def probe_specs() -> list[dict]:
    return [{"label": f"probe{i + 1}-kv{CAPACITIES[condition]}", "kv_capacity": CAPACITIES[condition]}
            for i, condition in enumerate(ORDER)]


def summarize_window(rows: list[dict], elapsed_s: float) -> dict:
    if not rows or elapsed_s <= 0:
        raise ValueError("No positive measured window")
    if any(row["dt_s"] <= 0 or row["resident"] < 1 or row["emitted"] < 0 for row in rows):
        raise ValueError("Invalid measured iteration")
    dt = sum(row["dt_s"] for row in rows)
    tokens = sum(row["emitted"] for row in rows)
    drafted = sum(row["drafted"] for row in rows)
    accepted = sum(row["accepted"] for row in rows)
    if not 0 <= accepted <= drafted or elapsed_s + .01 < dt:
        raise ValueError("Inconsistent acceptance or elapsed time")
    return {"iterations": len(rows), "window_s": elapsed_s, "logged_s": dt,
            "tokens_emitted": tokens, "tokens_per_s": tokens / elapsed_s,
            "resident_time_mean": sum(row["resident"] * row["dt_s"] for row in rows) / dt,
            "resident_max": max(row["resident"] for row in rows),
            "parked_time_mean": sum(row["parked"] * row["dt_s"] for row in rows) / dt,
            "mean_iteration_ms": dt * 1000 / len(rows),
            "drafted": drafted, "accepted": accepted,
            "acceptance": accepted / drafted if drafted else None}


class CapacitySampler(MemorySampler):
    def __init__(self):
        super().__init__()
        self.utilization = []

    def sample(self):
        super().sample()
        if self._nvml is not None:
            try:
                self.utilization.append({"t": time.time(),
                                         "gpu_percent": int(self._nvml.nvmlDeviceGetUtilizationRates(self._handle).gpu)})
            except Exception:
                pass

    def window_utilization(self, start: float, end: float) -> dict:
        values = [row["gpu_percent"] for row in self.utilization if start <= row["t"] <= end]
        return {"n_samples": len(values), "mean_percent": sum(values) / len(values) if values else None,
                "min_percent": min(values) if values else None, "max_percent": max(values) if values else None}


class CapacityProbeEngine(SparseSpecEngine):
    """Disposable engine: deliberately interrupt after a fixed elapsed window."""

    def capacity_probe(self, prompts):
        import torch

        from ssgrpo.engine.sparsespec_engine import _TrackingScheduler
        from ssgrpo.engine.sparsespec_memory import _BoundedAdmission

        original_admit = _BoundedAdmission.admit_requests
        original_log = _TrackingScheduler.log_performance_metrics
        rows, context = [], {}
        started = time.perf_counter()
        measured_start = measured_start_clock = None
        last_t = None
        stop_reason = "completed_batch"
        final_scheduler = None

        def admit(scheduler, pending):
            result = original_admit(scheduler, pending)
            context.update(resident=len(scheduler.active_requests), parked=len(scheduler.offload_requests),
                           pending=len(pending), resident_kv=sum(r.len_kv_cache for r in scheduler.active_requests))
            return result

        def log(scheduler, elapsed):
            nonlocal measured_start, measured_start_clock, last_t, stop_reason, final_scheduler
            original_log(scheduler, elapsed)
            final_scheduler = scheduler
            entry = scheduler.logs[-1]
            i = len(scheduler.logs) - 1
            now = time.perf_counter()
            if i == WARMUP_STEPS - 1:
                measured_start, measured_start_clock = entry.t, now
            elif i >= WARMUP_STEPS:
                rows.append({"i": i, "t": entry.t, "dt_s": entry.t - last_t, **context,
                             "unfinished": scheduler._unfinished, "emitted": entry.tokens_emitted,
                             "drafted": entry.tokens_drafted, "accepted": entry.tokens_accepted,
                             "free_gpu": scheduler.kv_pool.num_free_pages,
                             "offload_pages": scheduler.admission_stats["offload_pages"],
                             "restore_pages": scheduler.admission_stats["restore_pages"]})
            last_t = entry.t
            if (i + 1) % 2048 == 0:
                print(f"[capacity] kv={self.kv_capacity} i={i + 1} resident={context['resident']} "
                      f"parked={context['parked']} emitted={sum(row['emitted'] for row in rows)}", flush=True)
            if measured_start_clock is not None and now - measured_start_clock >= MEASURE_S:
                stop_reason = "measurement_window"
                raise ProfileLimit(stop_reason)
            if now - started >= MAX_PROBE_S:
                stop_reason = "safety_time_limit"
                raise ProfileLimit(stop_reason)

        _BoundedAdmission.admit_requests = admit
        _TrackingScheduler.log_performance_metrics = log
        try:
            try:
                self.generate(prompts, C.SAMPLES_PER_PROMPT, C.ROLLOUT_TEMPERATURE, C.MAX_RESPONSE_TOKENS)
            except ProfileLimit:
                pass
        finally:
            _BoundedAdmission.admit_requests = original_admit
            _TrackingScheduler.log_performance_metrics = original_log
            torch.cuda.synchronize()
            self._failed = True  # discard; interrupted requests remain live
        ended = time.time()
        if measured_start is None or stop_reason != "measurement_window":
            raise RuntimeError(f"Incomplete fixed-duration probe: {stop_reason}")
        result = {"measurement_start": measured_start, "measurement_end": ended,
                  "stop_reason": stop_reason, "warmup_iterations": WARMUP_STEPS,
                  "summary": summarize_window(rows, ended - measured_start),
                  "engine_meta": self._metadata(), "admission": dict(final_scheduler.admission_stats),
                  "unfinished": final_scheduler._unfinished, "iteration_rows": rows,
                  "partial_batch_not_valid_samples": True}
        return result


def cgroup_memory() -> dict:
    result = {}
    for name in ("memory.current", "memory.peak", "memory.max"):
        try:
            result[name] = (Path("/sys/fs/cgroup") / name).read_text().strip()
        except OSError:
            result[name] = None
    return result


def run_capacity(out_dir: str, git_sha: str, image_id: str, commit) -> dict:
    from ssgrpo.bench.jobs import prompts_sha, save_meta, write_jsonl_gz
    from ssgrpo.engine.worker import EngineClient
    from ssgrpo.grpo_loop import env_info
    from ssgrpo.results import checkpoint

    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=False)
    report = {"status": "running", "kind": "cache-capacity-screening", "git_sha": git_sha,
              "base_image": image_id, "started": time.time(), "gpu_requested": "H100!",
              "host_ram_requested_gib": 128, "cpu_requested": 4,
              "command": f"modal run --detach modal_app/sparsespec.py::capacity --run {root.name}",
              "capacities": CAPACITIES, "order": probe_specs(), "warmup_steps": WARMUP_STEPS,
              "measurement_s": MEASURE_S, "max_probe_s": MAX_PROBE_S,
              "checkpoint": checkpoint(0), "seed": 0,
              "sampling": {"n": C.SAMPLES_PER_PROMPT, "temperature": C.ROLLOUT_TEMPERATURE,
                           "top_p": C.ROLLOUT_TOP_P, "top_k": C.ROLLOUT_TOP_K,
                           "max_tokens": C.MAX_RESPONSE_TOKENS}, "probes": [],
              "interpretation": "Partial fixed-duration diagnostic. Trajectories/context mixes differ. "
                                "No quality, research speedup or final memory-budget claim; defaults unchanged."}

    def save():
        save_meta(root, report)
        commit()

    save()
    try:
        inputs = Path("/root/capacity-inputs")
        items = json.loads((inputs / "prompts.json").read_text())
        reference = json.loads((inputs / "meta.json").read_text())
        prompts = [item["prompt_ids"] for item in items]
        if len(prompts) != C.PROMPTS_PER_STEP or prompts_sha(prompts) != reference["prompts_sha"]:
            raise RuntimeError("Saved first-batch prompt identity changed")
        report.update(prompts_sha=prompts_sha(prompts), env=env_info((), gpu_pin="H100!", git_sha=git_sha))
        save()
        for spec in probe_specs():
            client = None
            entry = {**spec, "status": "running", "cgroup_before": cgroup_memory()}
            report["probes"].append(entry)
            save()
            try:
                print(f"[capacity] starting {spec['label']}", flush=True)
                began = time.time()
                # This probe patches the synchronous scheduler; keep the mode it was written for.
                client = EngineClient("ssgrpo.engine.sparsespec_capacity:CapacityProbeEngine", **checkpoint(0),
                                      cuda_graphs=False, async_cpu=False, reserve="cap",
                                      seed=0, max_num_seqs=C.ROLLOUTS_PER_STEP, kv_capacity=spec["kv_capacity"])
                entry["engine_init_s"] = time.time() - began
                with CapacitySampler() as sampler:
                    detail = client.call("capacity_probe", prompts)
                write_jsonl_gz(root / "iterations" / f"{spec['label']}.jsonl.gz", detail.pop("iteration_rows"))
                write_jsonl_gz(root / "utilization" / f"{spec['label']}.jsonl.gz", sampler.utilization)
                entry.update(detail)
                entry["whole_probe_memory"] = sampler.summary()
                entry["measured_gpu_utilization"] = sampler.window_utilization(
                    detail["measurement_start"], detail["measurement_end"])
                entry["status"] = "done"
                print(f"[capacity] done {spec['label']}: {detail['summary']}", flush=True)
            except Exception:
                entry["status"], entry["error"] = "failed", traceback.format_exc()
                raise
            finally:
                if client is not None:
                    client.close()
                # cgroup peak is cumulative for the container, not per-arm RSS.
                entry["cgroup_after"] = cgroup_memory()
                save()
        aggregates = {}
        for capacity in CAPACITIES:
            cells = [p for p in report["probes"] if p["kv_capacity"] == capacity]
            aggregates[str(capacity)] = {"repetitions": len(cells),
                "mean_tokens_per_s": sum(p["summary"]["tokens_per_s"] for p in cells) / len(cells),
                "mean_resident": sum(p["summary"]["resident_time_mean"] for p in cells) / len(cells),
                "peak_live": max(p["admission"]["peak_live_requests"] for p in cells)}
        report["aggregates"] = aggregates
        report["large_to_small_rate_ratio"] = (aggregates[str(CAPACITIES[1])]["mean_tokens_per_s"]
                                                / aggregates[str(CAPACITIES[0])]["mean_tokens_per_s"])
        report["status"] = "completed"
    except Exception:
        report["status"], report["error"] = "failed", traceback.format_exc()
        raise
    finally:
        report["finished"] = time.time()
        save()
    return report
