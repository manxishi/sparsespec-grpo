"""Controlled HF host graph with matched primitives; diagnostic, not a sampler."""

from __future__ import annotations

import gc
import gzip
import hashlib
import inspect
import json
import math
import time
import traceback
from contextlib import contextmanager
from pathlib import Path
from types import MethodType


def cache_argument(model):
    """Require an explicit cache parameter; **kwargs can silently ignore typos."""
    parameters = inspect.signature(model.forward).parameters
    for name in ("past_key_values", "cache"):
        if name in parameters:
            return name
    raise ValueError("HF forward has no recognized explicit cache parameter")


def check_cache_growth(cache, expected, layers):
    lengths = [int(cache.get_seq_length(index)) for index in range(layers)]
    if lengths != [expected] * layers:
        raise RuntimeError(f"HF cache did not retain every layer's history: expected {expected}, got {lengths}")
    return lengths


@contextmanager
def capture_outputs(model, *, hf):
    """Copy layer outputs and raw logits before their storage can be reused."""
    import torch

    layers, logits, handles = {}, [], []
    core = model.model if hf else model

    def layer_hook(index):
        def record(module, args, output):
            value = output[0] if isinstance(output, tuple) else output
            value = value[0] if hf else value
            layers.setdefault(index, []).append(value.detach().cpu().clone())
        return record

    def record_logits(module, args, output):
        value = output[0] if hf else output
        logits.append(value.detach().cpu().clone())

    try:
        for index, layer in enumerate(core.layers):
            handles.append(layer.register_forward_hook(layer_hook(index)))
        handles.append(model.lm_head.register_forward_hook(record_logits))
        yield layers, logits
    finally:
        for handle in handles:
            handle.remove()
        for index, chunks in list(layers.items()):
            layers[index] = torch.cat(chunks, dim=0)


def explicit_attention(q, kv, start):
    """Independent fp32 GQA attention, including the complete causal prefix."""
    import torch

    groups = q.shape[1] // kv.shape[3]
    keys = kv[:, 0, 0].repeat_interleave(groups, dim=1).transpose(0, 1).float()
    values = kv[:, 1, 0].repeat_interleave(groups, dim=1).transpose(0, 1).float()
    scores = q.transpose(0, 1).float() @ keys.transpose(-2, -1) / math.sqrt(q.shape[-1])
    positions = torch.arange(start, start + q.shape[0], device=q.device)
    visible = torch.arange(kv.shape[0], device=q.device)[None, :] <= positions[:, None]
    return (scores.masked_fill(~visible, -torch.inf).softmax(-1) @ values).transpose(0, 1)


def explicit_rope(x, start, theta):
    """Independent default RoPE, with fp32 frequencies and one output cast."""
    import torch

    inverse = 1.0 / (theta ** (torch.arange(0, x.shape[-1], 2, device=x.device).float() / x.shape[-1]))
    angles = torch.arange(start, start + x.shape[0], device=x.device).float()[:, None] * inverse
    angles = torch.cat((angles, angles), dim=-1)[:, None, :]
    first, second = x.float().chunk(2, dim=-1)
    rotated = torch.cat((-second, first), dim=-1)
    return (x.float() * angles.cos() + rotated * angles.sin()).to(x.dtype)


@contextmanager
def matched_operators(model, capacity, *, attention_mode):
    """Keep HF's decoder graph; own weights, KV buffers and metadata independently.

    Shared FlashInfer kernels intentionally control numerical choices. Explicit
    fp32 attention/RoPE audits are independent local checks, not an end-to-end
    error bound or an equivalence test.
    """
    import flashinfer
    import torch
    import torch.nn.functional as F
    from flashinfer.attention import BatchAttention
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm

    from ssgrpo.engine.sparsespec_numerics import tensor_gap

    if attention_mode not in ("native", "fp32"):
        raise ValueError("Unknown controlled attention mode")
    cfg = model.config
    parameters = getattr(cfg, "rope_parameters", None) or {}
    theta = parameters.get("rope_theta", getattr(cfg, "rope_theta", None))
    if theta is None or parameters.get("rope_type", "default") != "default":
        raise ValueError("This diagnostic supports default, unscaled RoPE only")
    heads, kv_heads, dim = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    storage = torch.empty((cfg.num_hidden_layers, capacity, 2, 1, kv_heads, dim),
                          device=model.device, dtype=torch.bfloat16)
    wrapper = BatchAttention(kv_layout="NHD", device=str(model.device))
    state = {"start": 0, "end": 0, "seen": [0] * cfg.num_hidden_layers,
             "attention_mode": attention_mode, "rope_theta": theta, "audits": []}
    saved, fused = [], {}

    def patch(obj, name, fn):
        saved.append((obj, name, name in obj.__dict__, getattr(obj, name)))
        setattr(obj, name, MethodType(fn, obj))

    def rms(self, x):
        return flashinfer.norm.rmsnorm(x.reshape(-1, x.shape[-1]), self.weight,
                                      self.variance_epsilon).reshape(x.shape)

    def mlp(self, x):
        shape = x.shape
        projected = F.linear(x.reshape(-1, shape[-1]), fused[id(self)])
        return self.down_proj(flashinfer.activation.silu_and_mul(projected)).reshape(shape)

    def attention(self, hidden_states, position_embeddings=None, attention_mask=None,
                  past_key_values=None, cache=None, **kwargs):
        if past_key_values is not None or cache is not None or hidden_states.shape[0] != 1:
            raise ValueError("Controlled reference owns a single-sequence cache")
        index, start, end = self.layer_idx, state["start"], state["end"]
        if state["seen"][index] != start or hidden_states.shape[1] != end - start:
            raise RuntimeError("Controlled reference cache append is misaligned")
        position_ids = kwargs.get("position_ids")
        if position_ids is None or not torch.equal(position_ids[0], torch.arange(start, end, device=model.device)):
            raise RuntimeError("HF reference received incorrect absolute positions")
        flat = hidden_states[0]
        projected = F.linear(flat, fused[id(self)])
        q, k, v = projected.split((heads * dim, kv_heads * dim, kv_heads * dim), dim=-1)
        q = flashinfer.norm.qk_rmsnorm(q.reshape(-1, heads, dim), self.q_norm.weight, self.q_norm.variance_epsilon)
        k = flashinfer.norm.qk_rmsnorm(k.reshape(-1, kv_heads, dim), self.k_norm.weight, self.k_norm.variance_epsilon)
        v = v.reshape(-1, kv_heads, dim)
        reference_q, reference_k = explicit_rope(q, start, theta), explicit_rope(k, start, theta)
        flashinfer.apply_rope_persistent_in_place(q, k, state["qo_indptr"], state["offsets"], state["batch_size"],
                                                 interleave=False, rope_scale=1.0, rope_theta=theta)
        storage[index, start:end, 0, 0] = k
        storage[index, start:end, 1, 0] = v
        state["seen"][index] = end
        actual, _ = wrapper.run(q, kv_cache=storage[index], kv_indices=state["indices"])
        expected = explicit_attention(q, storage[index, :end], start)
        state["audits"].append({"layer": index, "query_start": start, "query_tokens": end - start,
                                "attention_vs_fp32": tensor_gap(actual, expected),
                                "rope_q_vs_fp32": tensor_gap(q, reference_q),
                                "rope_k_vs_fp32": tensor_gap(k, reference_k)})
        output = actual if attention_mode == "native" else expected.to(q.dtype)
        return self.o_proj(output.reshape(end - start, heads * dim))[None], None

    def prepare(start, end):
        if not 0 <= start < end <= capacity or any(position != start for position in state["seen"]):
            raise RuntimeError("Controlled chunks must be consecutive, complete forwards")
        state.update({"start": start, "end": end,
                      "qo_indptr": torch.tensor([0, end - start], device=model.device, dtype=torch.int32),
                      "offsets": torch.tensor([start], device=model.device, dtype=torch.int32),
                      "batch_size": torch.tensor([1], device=model.device, dtype=torch.int32),
                      "indices": torch.arange(end, device=model.device, dtype=torch.int32)})
        kv_indptr = torch.tensor([0, end], device=model.device, dtype=torch.int32)
        wrapper.plan(state["qo_indptr"], kv_indptr, kv_indptr[1:], heads, kv_heads, dim, dim, 1,
                     causal=True, q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16)

    try:
        for module in model.modules():
            if isinstance(module, Qwen3RMSNorm):
                patch(module, "forward", rms)
        for layer in model.model.layers:
            attn = layer.self_attn
            if any(projection.bias is not None for projection in (attn.q_proj, attn.k_proj, attn.v_proj)):
                raise ValueError("Unexpected biased checkpoint projections")
            fused[id(attn)] = torch.cat([getattr(attn, name).weight for name in ("q_proj", "k_proj", "v_proj")], dim=0)
            fused[id(layer.mlp)] = torch.cat([layer.mlp.gate_proj.weight, layer.mlp.up_proj.weight], dim=0)
            patch(attn, "forward", attention)
            patch(layer.mlp, "forward", mlp)
        yield state, prepare
    finally:
        for obj, name, was_instance_attribute, original in reversed(saved):
            if was_instance_attribute:
                setattr(obj, name, original)
            else:
                delattr(obj, name)


def compare_outputs(native, reference, native_layers, reference_layers, ids):
    import torch

    from ssgrpo.engine.sparsespec_numerics import tensor_gap

    if native.shape != reference.shape or native.shape[0] != len(ids) - 1:
        raise RuntimeError("Logit sequence lengths do not match shifted targets")
    lp_native, lp_reference = [], []
    total_abs = total_squared = reference_squared = maximum = 0.0
    count = native.numel()
    for start in range(0, native.shape[0], 64):
        a, b = native[start:start + 64].cuda().float(), reference[start:start + 64].cuda().float()
        difference = a - b
        total_abs += difference.abs().sum().item()
        total_squared += difference.square().sum().item()
        reference_squared += b.square().sum().item()
        maximum = max(maximum, difference.abs().max().item())
        targets = torch.tensor(ids[start + 1:start + 1 + a.shape[0]], device=a.device)[:, None]
        lp_native.extend(a.log_softmax(-1).gather(1, targets).flatten().tolist())
        lp_reference.extend(b.log_softmax(-1).gather(1, targets).flatten().tolist())
    positions = sorted({position for position in (0, 15, 16, 254, 255, 256, 510, 511, 512, native.shape[0] - 1)
                        if 0 <= position < native.shape[0]})
    log_p = native[positions].cuda().float().log_softmax(-1)
    log_q = reference[positions].cuda().float().log_softmax(-1)
    p, q = log_p.exp(), log_q.exp()
    return {"full_vocab_logit_gap": {"mean_abs": total_abs / count, "max_abs": maximum,
                                      "relative_rms": math.sqrt(total_squared / max(reference_squared, 1e-24))},
            "target_logprob_gap": tensor_gap(torch.tensor(lp_native), torch.tensor(lp_reference)),
            "native_logprobs": lp_native, "reference_logprobs": lp_reference,
            "selected_position_distribution": {"positions": positions,
                "kl_native_to_reference": (p * (log_p - log_q)).sum(-1).tolist(),
                "total_variation": ((p - q).abs().sum(-1) * 0.5).tolist()},
            "layer_gaps": {str(index): tensor_gap(native_layers[index], reference_layers[index]) for index in native_layers}}


def diagnose(out_dir, git_sha, image_id, commit):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, DynamicCache
    from transformers.models.qwen3 import modeling_qwen3

    from ssgrpo.data import build_prompt_ids, load_rq4_heldout
    from ssgrpo.engine.sparsespec_engine import SparseSpecEngine
    from ssgrpo.engine.sparsespec_numerics import compare_weights, tensor_gap
    from ssgrpo.engine.sparsespec_validation import SMOKE_KWARGS
    from ssgrpo.results import checkpoint

    out = Path(out_dir)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    out.mkdir(parents=True)
    report = {"status": "running", "kind": "matched-operator-HF-reference", "git_sha": git_sha,
              "base_image": image_id, "checkpoint": checkpoint(0), "started": time.time(),
              "torch": str(torch.__version__), "transformers": transformers.__version__,
              "cuda": str(torch.version.cuda),
              "hf_source_sha256": hashlib.sha256(inspect.getsource(modeling_qwen3).encode()).hexdigest(),
              "gpu": torch.cuda.get_device_name(0), "sampling": "None: fixed-text teacher-forced scoring",
              "legacy_hf_diagnostic_limit": 0.03, "cases": {}}
    old_precision, old_tf32 = torch.get_float32_matmul_precision(), torch.backends.cuda.matmul.allow_tf32

    def save():
        (out / "meta.json").write_text(json.dumps(report, indent=2))
        commit()

    save()
    try:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        report["backend_settings"] = {"float32_matmul_precision": torch.get_float32_matmul_precision(),
            "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "allow_bf16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction}
        engine = SparseSpecEngine(**checkpoint(0), **SMOKE_KWARGS)
        reference = AutoModelForCausalLM.from_pretrained(engine.local_path, dtype=torch.bfloat16,
                                                         attn_implementation="eager").to("cuda:0").eval()
        report["engine"] = engine._metadata()
        report["weight_identity"] = compare_weights(engine._model, reference)
        hf_cache_argument = cache_argument(reference)
        report["hf_cache_argument"] = hf_cache_argument
        cases = []
        for item in load_rq4_heldout()[:2]:
            suffix = "Let us work through the problem carefully. The final answer is \\boxed{" + item["answer"] + "}."
            ids = build_prompt_ids(engine.tokenizer, item["problem"]) + engine.tokenizer.encode(suffix, add_special_tokens=False)
            cases.append((item["id"] + "-chunk256", ids, 256))
        baseline_path = Path("/root/baseline-drift/samples_step000.jsonl.gz")
        with gzip.open(baseline_path, "rt") as stream:
            baseline = json.loads(next(stream))
        long_ids = (baseline["prompt_ids"] + baseline["resp_ids"])[:530]
        if len(long_ids) != 530:
            raise ValueError("Frozen calibration sequence is shorter than the chunk-boundary test")
        report["baseline_input_sha256"] = hashlib.sha256(baseline_path.read_bytes()).hexdigest()
        cases.extend((("baseline-prefix530-chunk256", long_ids, 256), ("baseline-prefix530-chunk16", long_ids, 16)))
        for label, ids, chunk in cases:
            print(f"[matched] {label}: native", flush=True)
            engine.chunk_size = chunk
            with capture_outputs(engine._model, hf=False) as (native_layers, native_chunks):
                native_lp = engine.prompt_logprobs(ids)
            native_logits = torch.cat(native_chunks)
            del native_chunks
            cell = {"token_ids": ids, "chunk_size": chunk, "scoring_tokens": len(ids) - 1, "variants": {}}
            report["cases"][label] = cell
            for mode in ("stock_hf_eager", "matched_native", "matched_fp32_attention"):
                print(f"[matched] {label}: {mode}", flush=True)
                cache = DynamicCache(config=reference.config) if mode == "stock_hf_eager" else None
                stock_cache_lengths = []

                def score(prepare=None):
                    with capture_outputs(reference, hf=True) as (layers, chunks):
                        for start in range(0, len(ids) - 1, chunk):
                            end = min(start + chunk, len(ids) - 1)
                            if prepare is not None:
                                prepare(start, end)
                            seq = torch.tensor(ids[start:end], device="cuda:0")[None]
                            positions = torch.arange(start, end, device="cuda:0")[None]
                            reference(seq, position_ids=positions, **{hf_cache_argument: cache}, use_cache=cache is not None)
                            if cache is not None:
                                stock_cache_lengths.append(check_cache_growth(cache, end, reference.config.num_hidden_layers))
                    return layers, torch.cat(chunks)

                with torch.inference_mode():
                    if mode == "stock_hf_eager":
                        layers, logits = score()
                        audits = []
                    else:
                        with matched_operators(reference, len(ids) + 16,
                                attention_mode="native" if mode == "matched_native" else "fp32") as (state, prepare):
                            layers, logits = score(prepare)
                            audits = state["audits"]
                    result = compare_outputs(native_logits, logits, native_layers, layers, ids)
                    result["native_capture_vs_public_scoring"] = tensor_gap(torch.tensor(native_lp), torch.tensor(result["native_logprobs"]))
                result["local_operator_audits"] = audits
                if mode == "stock_hf_eager":
                    result["legacy_hf_diagnostic_pass"] = result["target_logprob_gap"]["mean_abs"] < report["legacy_hf_diagnostic_limit"]
                    result["stock_cache_lengths"] = stock_cache_lengths
                cell["variants"][mode] = result
                del layers, logits, cache
                gc.collect()
                save()
            del native_layers, native_logits
        report["status"] = "completed"
        report["interpretation"] = "Controlled shared primitives test arithmetic/model wiring; local fp32 audits are independent. Legacy diagnostic unchanged; no sampling-equivalence or performance claim."
        return report
    except Exception:
        report["status"], report["error"] = "failed", traceback.format_exc()
        raise
    finally:
        torch.set_float32_matmul_precision(old_precision)
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
        report["finished"] = time.time()
        save()
