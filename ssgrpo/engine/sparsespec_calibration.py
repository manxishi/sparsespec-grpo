"""Localize chunk dependence and calibrate against frozen baseline responses."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import time
import traceback
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def inspect_scoring_attention(cells: list):
    """Inspect first-layer full-cache scoring; reference outputs stay diagnostic."""
    import torch
    from serve.model.model import KVPool

    from ssgrpo.engine.sparsespec_numerics import tensor_gap

    original = KVPool.batch_attn_fwd

    def attention(pool, q, layer_idx):
        output = original(pool, q, layer_idx)
        if layer_idx != 0 or pool.kv_cache_class.__name__ != "FullCachePtr":
            return output
        meta = pool.attn_metadata
        if meta["batch_size_host"] != 1:
            raise RuntimeError("Scoring inspection expects one sequence")
        offset = int(meta["pos_offsets"][0])
        size = offset + q.shape[0]
        if int(meta["kv_indptr"][1]) - int(meta["kv_indptr"][0]) != size:
            raise RuntimeError("Scoring page table does not match absolute query positions")
        pages = meta["kv_indices"][:size].long()
        kv = pool._physical_mem_gpu[layer_idx, pages, :, 0]
        groups = pool.num_qo_heads // pool.num_kv_heads
        keys = kv[:, 0].repeat_interleave(groups, dim=1).transpose(0, 1).float()
        values = kv[:, 1].repeat_interleave(groups, dim=1).transpose(0, 1).float()
        query = q.transpose(0, 1).float()
        scores = query @ keys.transpose(-2, -1) / math.sqrt(pool.head_dim)
        visible = torch.arange(size, device=q.device)[None, :] <= torch.arange(offset, size, device=q.device)[:, None]
        expected = (scores.masked_fill(~visible, -torch.inf).softmax(-1) @ values).transpose(0, 1)
        cells.append({"query_start": offset, "query_tokens": q.shape[0], "context_tokens": size,
                      "native_vs_fp32": tensor_gap(output, expected)})
        return output

    KVPool.batch_attn_fwd = attention
    try:
        yield
    finally:
        KVPool.batch_attn_fwd = original


def calibrate(out_dir: str, git_sha: str, image_id: str, commit) -> dict:
    import torch

    from ssgrpo.data import build_prompt_ids, load_rq4_heldout
    from ssgrpo.engine.sparsespec_engine import SparseSpecEngine
    from ssgrpo.engine.sparsespec_numerics import capture_stages, tensor_gap
    from ssgrpo.engine.sparsespec_validation import SMOKE_KWARGS
    from ssgrpo.results import checkpoint

    out = Path(out_dir)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    out.mkdir(parents=True)
    report = {"status": "running", "kind": "chunk-localization-and-response-calibration",
              "git_sha": git_sha, "base_image": image_id, "started": time.time(),
              "checkpoint": checkpoint(0), "gpu": torch.cuda.get_device_name(0),
              "torch": str(torch.__version__), "sampling": "None: fixed-text scoring"}
    old_precision = torch.get_float32_matmul_precision()
    old_tf32 = torch.backends.cuda.matmul.allow_tf32

    def save():
        (out / "meta.json").write_text(json.dumps(report, indent=2))
        commit()

    save()
    try:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        engine = SparseSpecEngine(**checkpoint(0), **SMOKE_KWARGS)
        report["engine"] = engine._metadata()
        item = load_rq4_heldout()[0]
        suffix = "Let us work through the problem carefully. The final answer is \\boxed{" + item["answer"] + "}."
        ids = build_prompt_ids(engine.tokenizer, item["problem"]) + engine.tokenizer.encode(suffix, add_special_tokens=False)
        report["localization"] = {"id": item["id"], "token_ids": ids}
        captures, scores = {}, {}
        for chunk in (256, 16):
            print(f"[calibration] native scoring chunks={chunk}", flush=True)
            engine.chunk_size = chunk
            checks = []
            with capture_stages(engine._model, hf=False) as stages, inspect_scoring_attention(checks):
                scores[chunk] = engine.prompt_logprobs(ids)
            captures[chunk] = stages
            report["localization"][f"attention_chunk{chunk}"] = checks
        report["localization"]["stage_gaps"] = {
            key: tensor_gap(captures[16][key], captures[256][key]) for key in captures[256]}
        report["localization"]["logprob_gap"] = tensor_gap(torch.tensor(scores[16]), torch.tensor(scores[256]))
        # Replay each fused projection on exactly the same captured activations
        # using both GEMM shapes, so inherited activation error cannot confound it.
        with torch.inference_mode():
            layer = engine._model.layers[0]
            replay = {}
            for name, module, source in (("qkv", layer.self_attn.wqkv, "input_norm"),
                                          ("gate_up", layer.mlp.w12, "post_norm")):
                x = captures[256][source].to("cuda:0", dtype=torch.bfloat16)
                whole = module(x)
                pieces = torch.cat([module(part) for part in x.split(16)], dim=0)
                replay[name] = tensor_gap(pieces, whole)
            report["localization"]["same_input_projection_chunk16_vs_whole"] = replay
        save()
        engine.chunk_size = 256
        root = Path("/root/baseline-drift")
        sample_path = root / "samples_step000.jsonl.gz"
        score_path = root / "drift.json"
        report["calibration_inputs"] = {
            "samples": "results/baseline-vllm-seed0/drift/samples_step000.jsonl.gz",
            "scores": "results/baseline-vllm-seed0/drift/drift.json",
            "samples_sha256": hashlib.sha256(sample_path.read_bytes()).hexdigest(),
            "scores_sha256": hashlib.sha256(score_path.read_bytes()).hexdigest(),
            "selection": "first four nonempty responses in frozen order", "chunk_size": 256}
        with gzip.open(sample_path, "rt") as stream:
            samples = [json.loads(line) for line in stream if line.strip()]
        samples = [sample for sample in samples if sample["resp_ids"]]
        baseline = json.loads(score_path.read_text())["0"]
        if len(samples) != len(baseline["seq_ntok"]) or len(samples) != len(baseline["seq_logprob"]):
            raise RuntimeError("Frozen samples and score arrays do not align")
        cells = []
        report["response_calibration"] = cells
        for i, sample in enumerate(samples[:4]):
            prompt, response = sample["prompt_ids"], sample["resp_ids"]
            if not prompt or len(response) != baseline["seq_ntok"][i]:
                raise RuntimeError("Baseline response/token counts do not align")
            print(f"[calibration] response {sample['id']}, {len(response)} tokens", flush=True)
            lp = engine.prompt_logprobs(prompt + response)
            selected = lp[len(prompt) - 1:]
            if len(selected) != len(response):
                raise RuntimeError("Response-only logprob slice is misaligned")
            native_sum = sum(selected)
            baseline_sum = baseline["seq_logprob"][i]
            cells.append({"id": sample["id"], "n_tokens": len(response), "native_logprob_sum": native_sum,
                          "vllm_logprob_sum": baseline_sum,
                          "native_minus_vllm_nll": (baseline_sum - native_sum) / len(response)})
            save()
        report["token_weighted_nll_difference"] = sum(
            cell["vllm_logprob_sum"] - cell["native_logprob_sum"] for cell in cells) / sum(cell["n_tokens"] for cell in cells)
        report["status"] = "completed"
        report["interpretation"] = "Four fixed baseline responses are calibration only; no RQ4 equivalence conclusion or threshold change."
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
