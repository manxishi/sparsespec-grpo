"""Bounded real-model pressure tests; outputs are smoke evidence, not benchmarks."""

from __future__ import annotations

import gc
import io
import json
import time
import traceback
from pathlib import Path
from types import SimpleNamespace


def check_page_roundtrip(engine) -> dict:
    """Preserve actual KV bytes across fragmented CPU allocation and restoration."""
    import torch
    from serve.request.kv_cache_ptr.base import FullCachePtr

    from ssgrpo.engine.sparsespec_memory import _BoundedAdmission

    pool = engine._pool
    cache = FullCachePtr(pool)
    cache.allocate_tokens(7)
    original = torch.randn_like(pool._physical_mem_gpu[:, cache.indices])
    pool._physical_mem_gpu[:, cache.indices] = original
    # Reorder two free IDs without allocating/leaking them. Both transfer
    # directions must split this fragmented tail before upstream range copies.
    pool._free_cpu[-2], pool._free_cpu[-3] = pool._free_cpu[-3], pool._free_cpu[-2]
    stats = {"offload_pages": 0, "restore_pages": 0, "spec_offload_pages": 0}
    context = SimpleNamespace(kv_pool=pool, admission_stats=stats, _quiesce=lambda: None,
                              _progress_error=lambda message: RuntimeError(message))
    request = SimpleNamespace(kv_cache_ptr=cache, MAX_OFFLOADING_LEN=1024, status=SimpleNamespace(name="NORMAL"))
    while cache.indices:
        _BoundedAdmission._offload_chunk(context, request)
    _BoundedAdmission._restore_all(context, request)
    torch.cuda.synchronize()
    identical = torch.equal(pool._physical_mem_gpu[:, cache.indices], original)
    cache.retract_tokens(7)
    if not identical or pool.num_free_pages != pool.capacity or len(pool._free_cpu) != pool._MAX_CPU_CAPACITY:
        raise RuntimeError("Fragmented KV roundtrip changed bytes or leaked pages")
    return {"identical": identical, **stats}


def check_selected_roundtrip(engine, moved_pages: int) -> dict:
    """Force unsorted, multihead selections onto different physical KV pages."""
    import numpy as np
    import torch
    from serve.request.kv_cache_ptr.base import FullCachePtr

    from ssgrpo.engine.sparsespec_memory import _BoundedAdmission

    pool = engine._pool
    base = FullCachePtr(pool)
    base.allocate_tokens(256)
    cache, _ = engine._cache_class.from_kv_cache(base)
    original_ids = list(cache.indices)
    layers, heads = cache.selected_indices_buffer_gpu.shape[:2]
    rng = np.random.default_rng(912)
    logical = np.empty((layers, heads, 119), dtype=np.int32)
    for layer in range(layers):
        for head in range(heads):
            logical[layer, head] = rng.permutation(247)[:119]  # exclude nine newest positions
    selected = np.asarray(original_ids, dtype=np.int32)[logical]
    cache.selected_indices_buffer_gpu[..., :119] = torch.from_numpy(selected).to(pool.device)
    cache.len_selected_indices_gpu = 119
    cache.len_selected_indices_cpu = 0
    cache.len_loading_indices = 128
    original_kv = torch.randn_like(pool._physical_mem_gpu[:, cache.indices])
    pool._physical_mem_gpu[:, cache.indices] = original_kv
    # Force range splitting and first offload chunks smaller than the selection.
    pool._free_cpu[-2], pool._free_cpu[-3] = pool._free_cpu[-3], pool._free_cpu[-2]
    stats = {"offload_pages": 0, "restore_pages": 0, "spec_offload_pages": 0}
    context = SimpleNamespace(kv_pool=pool, admission_stats=stats, _quiesce=lambda: None,
                              _progress_error=lambda message: RuntimeError(message))
    request = SimpleNamespace(kv_cache_ptr=cache, MAX_OFFLOADING_LEN=17,
                              status=SimpleNamespace(name="DRAFT"))
    blockers = []
    try:
        while stats["offload_pages"] < moved_pages:
            request.MAX_OFFLOADING_LEN = min(17, moved_pages - stats["offload_pages"])
            _BoundedAdmission._offload_chunk(context, request)
        if cache.len_selected_indices_gpu != 0 or cache.len_selected_indices_cpu != 119:
            raise RuntimeError("Offload did not park every selected ID")
        # Reserve the freed old physical pages: restoration must relocate them.
        for page in original_ids[-moved_pages:]:
            pool._free_gpu.remove(page)
            blockers.append(page)
        request.MAX_OFFLOADING_LEN = 17
        _BoundedAdmission._restore_all(context, request)
        torch.cuda.synchronize()
        actual_physical = cache.selected_indices_buffer_gpu[..., :119].cpu().numpy()
        restored_ids = list(cache.indices)
        positions = {page: i for i, page in enumerate(restored_ids)}
        actual_logical = np.array([positions.get(int(page), -1) for page in actual_physical.flat],
                                  dtype=np.int32).reshape(actual_physical.shape)
        kv_equal = torch.equal(pool._physical_mem_gpu[:, cache.indices], original_kv)
        selection_equal = np.array_equal(actual_logical, logical)
        changed = sum(a != b for a, b in zip(original_ids, restored_ids))
        if (not kv_equal or not selection_equal or changed != moved_pages
                or cache.len_selected_indices_cpu != 0 or cache.len_selected_indices_gpu != 119):
            raise RuntimeError(f"Selected relocation failed: KV={kv_equal}, selected={selection_equal}, changed={changed}")
        per_head = [{"layer": layer, "head": head, "logical_before": logical[layer, head].tolist(),
                     "logical_after": actual_logical[layer, head].tolist()}
                    for layer in range(layers) for head in range(heads)]
        return {"kv_equal": kv_equal, "selected_identity_equal": selection_equal,
                "layers": layers, "heads": heads, "selected_per_head": 119,
                "moved_pages": moved_pages, "changed_physical_pages": changed,
                "old_physical_ids": original_ids, "new_physical_ids": restored_ids,
                "per_head": per_head, **stats}
    finally:
        torch.cuda.synchronize()
        cache.retract_tokens(cache.len_kv_cache)
        while cache.indices_cpu:
            pool.free_page_cpu(cache.indices_cpu.pop())
        for page in blockers:
            pool.free_page(page)
        if pool.num_free_pages != pool.capacity or not all(pool._host_page_free):
            raise RuntimeError("Selected relocation test leaked GPU/host pages")


def pressure(out_dir: str, git_sha: str, image_id: str, commit) -> dict:
    import torch

    from ssgrpo import config as C
    from ssgrpo.bench.jobs import prompts_sha, write_jsonl_gz
    from ssgrpo.data import build_prompt_ids, load_rq4_heldout
    from ssgrpo.engine.interface import write_step_logs
    from ssgrpo.engine.sparsespec_engine import SparseSpecEngine
    from ssgrpo.results import checkpoint

    out = Path(out_dir)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    out.mkdir(parents=True)
    report = {"status": "running", "kind": "cache-pressure-smoke", "git_sha": git_sha,
              "base_image": image_id, "checkpoint": checkpoint(0), "started": time.time(),
              "gpu": torch.cuda.get_device_name(0), "torch": str(torch.__version__),
              "seed": 0, "n": 2, "temperature": C.ROLLOUT_TEMPERATURE,
              "modes": {}}

    def save():
        (out / "meta.json").write_text(json.dumps(report, indent=2))
        commit()

    save()
    try:
        import array
        import numpy as np
        from serve.request.kv_cache_ptr.base import convert_physical_to_virtual
        from ssgrpo.engine.sparsespec_relocation import compiled_converter

        # Reproduce the pinned upstream defect independently of the new mixin.
        value = np.array([7, 2, 8], dtype=np.int32)[:, None, None]
        legacy = convert_physical_to_virtual(value.copy(), array.array("i", range(10)), 3, 10, 10)
        fixed = compiled_converter()(value.copy(), array.array("i", range(10)), 3, 10, 10)
        report["unsorted_counterexample"] = {"host_selected": [7, 2, 8], "expected": [-3, -8, -2],
                                             "legacy": legacy[:, 0, 0].tolist(), "fixed": fixed[:, 0, 0].tolist()}
        if report["unsorted_counterexample"]["legacy"] == [-3, -8, -2] or report["unsorted_counterexample"]["fixed"] != [-3, -8, -2]:
            raise RuntimeError("Selected relocation counterexample was not reproduced/corrected")
        save()
        for mode in ("sparse", "full", "streaming"):
            print(f"[pressure] {mode}", flush=True)
            engine = SparseSpecEngine(**checkpoint(0), kv_cache=mode, max_num_seqs=4,
                                     max_model_len=1024, kv_capacity=512, chunk_size=16,
                                     cuda_graphs=False, async_cpu=False, reserve="cap")
            record = {"engine": engine._metadata(), "roundtrip": check_page_roundtrip(engine), "scenarios": {}}
            report["modes"][mode] = record
            if mode != "full":
                record["selected_roundtrips"] = {"partial": check_selected_roundtrip(engine, 37),
                                                 "full": check_selected_roundtrip(engine, 256)}
                save()
            items = load_rq4_heldout()[:2]
            prompts = []
            filler = engine.tokenizer.encode(" Please show every intermediate calculation in detail.", add_special_tokens=False)
            user_end = engine.tokenizer.convert_tokens_to_ids("<|im_end|>")
            for item in items:
                ids = build_prompt_ids(engine.tokenizer, item["problem"])
                cut = ids.index(user_end)
                extra = 352 - len(ids)
                if extra < 0:
                    raise RuntimeError("Pressure prompt no longer fits its fixed length")
                padding = (filler * (extra // len(filler) + 1))[:extra]
                prompts.append(ids[:cut] + padding + ids[cut:])
            decode_prompts = [build_prompt_ids(engine.tokenizer, item["problem"]) for item in items]
            for scenario, inputs, cap in (("prefill", prompts, 128), ("decode", decode_prompts, 384)):
                print(f"[pressure] {mode}/{scenario}", flush=True)
                cell = {"prompts_sha": prompts_sha(inputs), "prompt_tokens": [len(prompt) for prompt in inputs], "max_tokens": cap}
                record["scenarios"][scenario] = cell
                result = engine.generate(inputs, report["n"], report["temperature"], cap)
                write_jsonl_gz(out / "samples" / f"{mode}-{scenario}.jsonl.gz", [
                    {"id": items[i // report["n"]]["id"], "sample_idx": i % report["n"],
                     "resp_ids": rollout.token_ids, "n_tokens": len(rollout.token_ids), "finish_reason": rollout.finish_reason}
                    for i, rollout in enumerate(result.rollouts)])
                stream = io.StringIO()
                write_step_logs(stream, result.step_logs, run=out.name, step=0,
                                engine=result.meta["engine"], t_start=result.t_start)
                write_jsonl_gz(out / "engine_logs" / f"{mode}-{scenario}.jsonl.gz", [json.loads(line) for line in stream.getvalue().splitlines()])
                cell["admission"] = result.meta["admission"]
                cell["tokens"] = sum(len(rollout.token_ids) for rollout in result.rollouts)
                cell["drafted"] = sum(log.tokens_drafted for log in result.step_logs)
                stats = cell["admission"]
                save()
                if (len(result.rollouts) != 4 or stats["offload_pages"] <= 0
                        or stats["restore_pages"] != stats["offload_pages"]):
                    raise RuntimeError(f"{mode}/{scenario} did not complete offload and restore")
                if scenario == "prefill" and stats["normal_restores"] <= 0:
                    raise RuntimeError(f"{mode} did not restore partial NORMAL prefill")
                if mode != "full" and (cell["drafted"] <= 0 or (scenario == "decode"
                        and (stats["spec_restores"] <= 0 or stats["spec_offload_pages"] <= 0))):
                    raise RuntimeError(f"{mode}/{scenario} did not exercise speculative cache paths")
            del engine, result
            gc.collect()
            torch.cuda.empty_cache()
        report["status"] = "passed"
        report["interpretation"] = "Small-cache stress smoke only; no performance or RQ4 claims."
        return report
    except Exception:
        report["status"] = "failed"
        report["error"] = traceback.format_exc()
        raise
    finally:
        report["finished"] = time.time()
        save()
