"""Bounded VERIFY attention and reload checks, separate from study generation."""

from __future__ import annotations

import gc
import json
import math
import time
import traceback
from contextlib import contextmanager
from pathlib import Path
from types import MethodType


class SparseVerifyCoverage:
    """Select bounded VERIFY audits after sparse drafting by the same request.

    Evidence is consumed at the next VERIFY, so one sparse block cannot qualify
    unrelated requests or later blocks. Early full-context VERIFYs use no budget.
    """

    def __init__(self, layers, limit=8):
        self.layers = frozenset(layers)
        if not self.layers or limit < 1:
            raise ValueError("Need audit layers and a positive request-round limit")
        self.limit = limit
        self.pending = {}
        self.selected = {}

    def observe(self, request_id, state, forward_index, context_tokens, loaded_tokens):
        if state == "DRAFT" and 0 < loaded_tokens < context_tokens:
            self.pending[request_id] = {
                "sparse_draft_forward": forward_index,
                "sparse_draft_context_tokens": context_tokens,
                "sparse_draft_loaded_tokens": loaded_tokens,
            }
        if state != "VERIFY":
            return None
        evidence = self.pending.pop(request_id, None)
        if evidence is None or len(self.selected) >= self.limit:
            return None
        if evidence["sparse_draft_forward"] >= forward_index:
            raise RuntimeError("Sparse drafting must precede the audited VERIFY")
        event = {"request_id": request_id, "model_forward": forward_index, **evidence}
        self.selected[(forward_index, request_id)] = set()
        return event

    def record(self, event, layer):
        key = (event["model_forward"], event["request_id"])
        if key not in self.selected or layer not in self.layers:
            raise RuntimeError("Attention audit does not match a selected request-round/layer")
        if layer in self.selected[key]:
            raise RuntimeError("Duplicate attention audit for a request-round/layer")
        self.selected[key].add(layer)

    def summary(self):
        complete = sum(layers == self.layers for layers in self.selected.values())
        return {"policy": "same-request-post-sparse-v1", "request_round_limit": self.limit,
                "required_layers": sorted(self.layers), "selected_request_rounds": len(self.selected),
                "complete_request_rounds": complete,
                "audited_request_ids": sorted({request_id for _, request_id in self.selected}),
                "pass": bool(self.selected) and complete == len(self.selected)}

    def require_complete(self):
        if not self.summary()["pass"]:
            raise RuntimeError("No complete same-request VERIFY audit after genuinely sparse drafting")


@contextmanager
def inspect_verify(engine, report: dict):
    """Compare real VERIFY attention against fp32 attention on identical Q/K/V.

    The reference uses the complete physical page table and an explicit causal
    mask. It never feeds reference outputs back into generation. Instrumentation
    makes these timings unsuitable for performance comparisons.
    """
    import torch
    from serve.scheduler.spec_scheduler import SpecScheduler

    from ssgrpo.engine.sparsespec_numerics import tensor_gap

    pool = engine._pool
    original_prepare = SpecScheduler.prepare_forward_inputs
    original_attention = pool.batch_attn_fwd
    current = {}
    coverage = SparseVerifyCoverage((0, pool.num_layers - 1))
    report.update({"attention_checks": [], "model_forwards": 0,
                   "verify_forwards": 0, "sparse_draft_requests": 0})

    def prepare(scheduler):
        host, device = original_prepare(scheduler)
        current.clear()
        if host is not None:
            report["model_forwards"] += 1
            current["metadata"] = host
            # Upstream removes all_kv_indices from the returned dictionaries,
            # retaining the complete table here for selected-index updates.
            current["all_kv_indices"] = scheduler.spec_cache_args["all_kv_indices_gpu"]
            current["states"] = [r.status.name for r in scheduler.active_requests]
            if "VERIFY" in current["states"]:
                report["verify_forwards"] += 1
            report["sparse_draft_requests"] += sum(
                r.status.name == "DRAFT" and r.len_loading_kv_cache < r.len_kv_cache
                for r in scheduler.active_requests)
            current["audits"] = {}
            for index, request in enumerate(scheduler.active_requests):
                event = coverage.observe(request.request_id, request.status.name, report["model_forwards"],
                                         request.len_kv_cache, request.len_loading_kv_cache)
                if event is not None:
                    current["audits"][index] = event
        return host, device

    def attention(self, q, layer_idx):
        output = original_attention(q, layer_idx)
        if layer_idx not in coverage.layers or not current:
            return output
        meta = current["metadata"]
        for i, event in current["audits"].items():
            begin, end = meta["token_indptr"][i:i + 2]
            kb, ke = meta["all_kv_indptr"][i:i + 2]
            indices = current["all_kv_indices"][kb:ke]
            offset = meta["pos_offsets"][i]
            if offset + end - begin != len(indices) or meta["kv_len_arr"][i] != len(indices):
                raise RuntimeError("VERIFY must attend to its complete causal context")
            pages = indices.to(dtype=torch.long)
            kv = self._physical_mem_gpu[layer_idx, pages, :, 0]
            groups = self.num_qo_heads // self.num_kv_heads
            keys = kv[:, 0].repeat_interleave(groups, dim=1).transpose(0, 1).float()
            values = kv[:, 1].repeat_interleave(groups, dim=1).transpose(0, 1).float()
            query = q[begin:end].transpose(0, 1).float()
            scores = query @ keys.transpose(-2, -1) / math.sqrt(self.head_dim)
            q_positions = torch.arange(offset, offset + end - begin, device=q.device)
            k_positions = torch.arange(len(indices), device=q.device)
            visible = k_positions[None, :] <= q_positions[:, None]
            expected = (scores.masked_fill(~visible, -torch.inf).softmax(-1) @ values).transpose(0, 1)
            unmasked = (scores.softmax(-1) @ values).transpose(0, 1)
            report["attention_checks"].append({
                "forward": report["verify_forwards"], "layer": layer_idx, "batch_slot": i,
                **event,
                "query_tokens": end - begin, "context_tokens": len(indices), "query_start": offset,
                "native_vs_fp32": tensor_gap(output[begin:end], expected),
                "native_vs_fp32_rounded": tensor_gap(output[begin:end], expected.to(output.dtype)),
                "unmasked_vs_causal": tensor_gap(unmasked, expected),
            })
            coverage.record(event, layer_idx)
        return output

    SpecScheduler.prepare_forward_inputs = prepare
    pool.batch_attn_fwd = MethodType(attention, pool)
    try:
        yield coverage
    finally:
        SpecScheduler.prepare_forward_inputs = original_prepare
        # The original is a bound class method, not an instance attribute.
        del pool.batch_attn_fwd
        report["coverage"] = coverage.summary()


def diagnose_verify(out_dir: str, git_sha: str, image_id: str, commit) -> dict:
    import torch

    from ssgrpo import config as C
    from ssgrpo.bench.jobs import prompts_sha, write_jsonl_gz
    from ssgrpo.data import build_prompt_ids, load_rq4_heldout
    from ssgrpo.engine.interface import write_step_logs
    from ssgrpo.engine.sparsespec_engine import SparseSpecEngine
    from ssgrpo.engine.sparsespec_numerics import tensor_gap
    from ssgrpo.engine.sparsespec_validation import SMOKE_KWARGS
    from ssgrpo.results import checkpoint

    out = Path(out_dir)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    out.mkdir(parents=True)
    report = {"status": "running", "kind": "verify-and-reload-diagnostic", "git_sha": git_sha,
              "base_image": image_id, "started": time.time(), "checkpoint": checkpoint(0),
              "gpu": torch.cuda.get_device_name(0), "torch": str(torch.__version__),
              "seed": 0, "temperature": C.ROLLOUT_TEMPERATURE, "n": 2, "max_tokens": 160}
    old_precision = torch.get_float32_matmul_precision()
    old_tf32 = torch.backends.cuda.matmul.allow_tf32

    def save():
        (out / "meta.json").write_text(json.dumps(report, indent=2))
        commit()

    save()
    try:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        # The collectors below hook the synchronous eager path.
        legacy = {"cuda_graphs": False, "async_cpu": False, "reserve": "cap"}
        engine = SparseSpecEngine(**checkpoint(0), **SMOKE_KWARGS, **legacy, weight_sync="inplace")
        report["engine"] = engine._metadata()
        items = load_rq4_heldout()[:2]
        prompts = [build_prompt_ids(engine.tokenizer, item["problem"]) for item in items]
        report["prompt_ids"] = [item["id"] for item in items]
        report["prompts_sha"] = prompts_sha(prompts)
        print("[verify] instrumented 2 x 2 rollout", flush=True)
        with inspect_verify(engine, report) as coverage:
            result = engine.generate(prompts, report["n"], report["temperature"], report["max_tokens"])
        write_jsonl_gz(out / "samples" / "diagnostic.jsonl.gz", [
            {"id": items[i // report["n"]]["id"], "sample_idx": i % report["n"],
             "resp_ids": r.token_ids, "n_tokens": len(r.token_ids), "finish_reason": r.finish_reason}
            for i, r in enumerate(result.rollouts)])
        with (out / "engine_logs.jsonl").open("w") as stream:
            write_step_logs(stream, result.step_logs, run=out.name, step=0,
                            engine=result.meta["engine"], t_start=result.t_start)
        report["accepted"] = sum(x.tokens_accepted for x in result.step_logs)
        report["drafted"] = sum(x.tokens_drafted for x in result.step_logs)
        save()
        coverage.require_complete()
        # The common cold-vs-in-place thresholds are unchanged. This direct
        # engine smoke does not replace the eventual LoopConfig(sync_test=True).
        ids = prompts[0] + engine.tokenizer.encode("The answer is 42.", add_special_tokens=False)
        before = engine.prompt_logprobs(ids)
        local0 = engine.local_path
        local100 = engine._resolve(**checkpoint(100))
        print("[verify] in-place reload step 100", flush=True)
        report["inplace_load_s"] = engine.load_weights(local100)
        updated = engine.prompt_logprobs(ids)
        cold = SparseSpecEngine(model=local100, **SMOKE_KWARGS, **legacy)
        report["inplace_vs_cold"] = tensor_gap(torch.tensor(updated), torch.tensor(cold.prompt_logprobs(ids)))
        report["visible_update"] = tensor_gap(torch.tensor(before), torch.tensor(updated))
        print("[verify] disk reload step 0", flush=True)
        report["disk_reload_s"] = cold.load_weights(local0)
        report["disk_reload_vs_initial"] = tensor_gap(torch.tensor(before), torch.tensor(cold.prompt_logprobs(ids)))
        report["weight_sync_pass"] = (report["inplace_vs_cold"]["mean_abs"] < 1e-3
            and report["visible_update"]["mean_abs"] > 1e-2
            and report["disk_reload_vs_initial"]["mean_abs"] < 1e-3)
        save()
        if not report["weight_sync_pass"]:
            raise RuntimeError("Weight reload smoke failed the shared thresholds")
        del cold
        gc.collect()
        torch.cuda.empty_cache()
        post = engine.generate(prompts[:1], 1, C.ROLLOUT_TEMPERATURE, 32)
        report["post_reload_tokens"] = len(post.rollouts[0].token_ids)
        report["status"] = "completed"
        report["interpretation"] = "Attention measurements require review; diagnostic timings and samples are not study data."
        return report
    except Exception:
        report["status"] = "failed"
        report["error"] = traceback.format_exc()
        raise
    finally:
        torch.set_float32_matmul_precision(old_precision)
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
        report["finished"] = time.time()
        save()
