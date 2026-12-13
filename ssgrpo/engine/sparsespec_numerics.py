"""Read-only model diagnosis: controlled reference arithmetic, never study sampling."""

from __future__ import annotations

import gc
import hashlib
import inspect
import json
import time
import traceback
from contextlib import contextmanager
from pathlib import Path
from types import MethodType


def tensor_gap(a, b) -> dict:
    import torch

    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")
    delta = (a.float() - b.float()).abs()
    if not torch.isfinite(delta).all():
        raise RuntimeError("Nonfinite numerical diagnostic")
    return {"mean_abs": float(delta.mean()), "max_abs": float(delta.max()),
            "relative_rms": float(delta.square().mean().sqrt() / b.float().square().mean().sqrt().clamp_min(1e-12))}


@contextmanager
def capture_stages(model, *, hf: bool):
    """Capture CPU copies at matching boundaries; restore hooks/direct methods."""
    import torch

    stages, handles, restored = {}, [], []

    def record(key, value):
        tensor = value[0] if isinstance(value, tuple) else value
        if hf:
            tensor = tensor[0]  # One reference sequence per forward.
        stages.setdefault(key, []).append(tensor.detach().reshape(tensor.shape[0], -1).float().cpu().clone())

    def hook(key):
        return lambda module, args, output: record(key, output)

    def before(key):
        return lambda module, args: record(key, args[0])

    core = model.model if hf else model
    handles.append(core.embed_tokens.register_forward_hook(hook("embedding")))
    for i, layer in enumerate(core.layers):
        handles.append(layer.register_forward_hook(hook(f"layer{i}.output")))
    layer = core.layers[0]
    for key, module in (("input_norm", layer.input_layernorm), ("post_norm", layer.post_attention_layernorm)):
        handles.append(module.register_forward_pre_hook(before(key + "_input")))
        handles.append(module.register_forward_hook(hook(key)))
    handles.append(layer.self_attn.o_proj.register_forward_pre_hook(before("attention_output")))
    handles.append(layer.mlp.down_proj.register_forward_pre_hook(before("activation_product")))
    if hf:
        for name in ("q_proj", "k_proj", "v_proj"):
            handles.append(getattr(layer.self_attn, name).register_forward_hook(hook(name)))
        for name in ("q_norm", "k_norm"):
            handles.append(getattr(layer.self_attn, name).register_forward_pre_hook(before(name + "_input")))
            handles.append(getattr(layer.self_attn, name).register_forward_hook(hook(name)))
    else:
        handles.append(layer.self_attn.wqkv.register_forward_hook(hook("qkv_projection")))
        handles.append(layer.mlp.w12.register_forward_hook(hook("gate_up_projection")))
        # Upstream invokes forward_qk directly, bypassing nn.Module hooks.
        for name in ("q_norm", "k_norm"):
            module = getattr(layer.self_attn, name)
            original = module.forward_qk

            def wrapped(x, original=original, name=name):
                record(name + "_input", x)
                output = original(x)
                record(name, output)
                return output

            restored.append((module, "forward_qk", original))
            module.forward_qk = wrapped
    try:
        yield stages
    finally:
        for handle in handles:
            handle.remove()
        for module, name, original in restored:
            setattr(module, name, original)
        for key, values in list(stages.items()):
            stages[key] = torch.cat(values, dim=0)
        if hf and all(k in stages for k in ("q_proj", "k_proj", "v_proj")):
            stages["qkv_projection"] = torch.cat([stages.pop(k) for k in ("q_proj", "k_proj", "v_proj")], dim=-1)


@contextmanager
def reference_arithmetic(model, *, mode: str, norm: bool, mlp: bool, rope: bool):
    """Patch only this diagnostic HF reference, restoring every method afterward."""
    import torch
    import torch.nn.functional as F
    from transformers.models.qwen3 import modeling_qwen3 as module

    saved, old_rope = [], module.apply_rotary_pos_emb
    old_mode = model.config._attn_implementation

    def patch(obj, name, fn):
        saved.append((obj, name, getattr(obj, name)))
        setattr(obj, name, MethodType(fn, obj))

    def rms(self, x):
        z = x.float()
        z = z * torch.rsqrt(z.square().mean(-1, keepdim=True) + self.variance_epsilon)
        return (z * self.weight.float()).to(x.dtype)

    def feedforward(self, x):
        gate, up = self.gate_proj(x), self.up_proj(x)
        return self.down_proj((F.silu(gate.float()) * up.float()).to(x.dtype))

    def frequencies(self, x, position_ids):
        freqs = position_ids[..., None].float() * self.inv_freq.to(device=x.device, dtype=torch.float32)
        angles = torch.cat((freqs, freqs), dim=-1)
        return angles.cos() * self.attention_scaling, angles.sin() * self.attention_scaling

    def rotate(q, k, cos, sin, unsqueeze_dim=1):
        cos, sin = cos.unsqueeze(unsqueeze_dim), sin.unsqueeze(unsqueeze_dim)
        return ((q.float() * cos + module.rotate_half(q.float()) * sin).to(q.dtype),
                (k.float() * cos + module.rotate_half(k.float()) * sin).to(k.dtype))

    try:
        model.set_attn_implementation(mode)
        if norm:
            for obj in model.modules():
                if isinstance(obj, module.Qwen3RMSNorm):
                    patch(obj, "forward", rms)
        if mlp:
            for layer in model.model.layers:
                patch(layer.mlp, "forward", feedforward)
        if rope:
            patch(model.model.rotary_emb, "forward", frequencies)
            module.apply_rotary_pos_emb = rotate
        yield
    finally:
        module.apply_rotary_pos_emb = old_rope
        for obj, name, original in reversed(saved):
            setattr(obj, name, original)
        model.set_attn_implementation(old_mode)


def compare_weights(native, reference) -> dict:
    import torch

    source, checked, mismatches = reference.state_dict(), 0, []
    for key, tensor in native.state_dict().items():
        hf_key = key if key.startswith("lm_head.") else "model." + key
        if ".wqkv." in key:
            expected = torch.cat([source[hf_key.replace("wqkv", p)] for p in ("q_proj", "k_proj", "v_proj")], 0)
        elif ".w12." in key:
            expected = torch.cat([source[hf_key.replace("w12", p)] for p in ("gate_proj", "up_proj")], 0)
        else:
            expected = source[hf_key]
        checked += 1
        if tensor.shape != expected.shape or not torch.equal(tensor, expected):
            mismatches.append(key)
    if mismatches:
        raise RuntimeError(f"Loaded weights differ from HF: {mismatches}")
    return {"checked_tensors": checked, "mismatches": mismatches}


def same_input_operators(engine, stages: dict) -> dict:
    """Replay operators on identical activations to separate local from inherited error."""
    import flashinfer
    import torch
    import torch.nn.functional as F

    layer = engine._model.layers[0]
    out = {}
    for name, module in (("input_norm", layer.input_layernorm), ("post_norm", layer.post_attention_layernorm),
                         ("q_norm", layer.self_attn.q_norm), ("k_norm", layer.self_attn.k_norm)):
        x = stages[name + "_input"].to(device="cuda:0", dtype=torch.bfloat16)
        if name in ("q_norm", "k_norm"):
            x = x.reshape(x.shape[0], -1, engine._model.config.head_dim)
            native = module.forward_qk(x)
        else:
            native = module(x)
        z = x.float()
        z = z * torch.rsqrt(z.square().mean(-1, keepdim=True) + module.eps)
        hf = module.weight * z.to(x.dtype)
        fused = (module.weight.float() * z).to(x.dtype)
        out[name] = {"flashinfer_vs_hf_rounding": tensor_gap(native, hf),
                     "flashinfer_vs_single_rounding": tensor_gap(native, fused)}
    projections = stages["gate_up_projection"].to(device="cuda:0", dtype=torch.bfloat16)
    gate, up = projections.chunk(2, dim=-1)
    native = flashinfer.activation.silu_and_mul(projections)
    out["silu_product"] = {"flashinfer_vs_hf_rounding": tensor_gap(native, F.silu(gate) * up),
        "flashinfer_vs_single_rounding": tensor_gap(native, (F.silu(gate.float()) * up.float()).to(gate.dtype))}
    return out


def diagnose(out_dir: str, git_sha: str, image_id: str, commit) -> dict:
    import torch
    import transformers
    from transformers import AutoModelForCausalLM
    from transformers.models.qwen3 import modeling_qwen3

    from ssgrpo.data import build_prompt_ids, load_rq4_heldout
    from ssgrpo.engine.sparsespec_engine import SparseSpecEngine
    from ssgrpo.engine.sparsespec_validation import SMOKE_KWARGS
    from ssgrpo.results import checkpoint

    out = Path(out_dir)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite {out}")
    out.mkdir(parents=True)
    report = {"status": "running", "kind": "numerical-diagnosis", "git_sha": git_sha,
              "base_image": image_id, "checkpoint": checkpoint(0), "started": time.time(),
              "torch": str(torch.__version__), "transformers": transformers.__version__,
              "gpu": torch.cuda.get_device_name(0), "original_threshold": 0.03,
              "hf_source_sha256": hashlib.sha256(inspect.getsource(modeling_qwen3).encode()).hexdigest()}
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    old_precision = torch.get_float32_matmul_precision()
    old_bf16_reduction = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction

    def save():
        (out / "meta.json").write_text(json.dumps(report, indent=2))
        commit()

    save()
    try:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        report["backend_settings"] = {"allow_tf32": False, "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "allow_bf16_reduced_precision_reduction": old_bf16_reduction}
        print("[numerics] loading native model", flush=True)
        engine = SparseSpecEngine(**checkpoint(0), **SMOKE_KWARGS)
        report["engine"] = {"name": engine.name, "version": engine.version, **engine._metadata()}
        report["sampling"] = "None: fixed-text teacher-forced scoring only"
        sequences = []
        for item in load_rq4_heldout()[:2]:
            suffix = "Let us work through the problem carefully. The final answer is \\boxed{" + item["answer"] + "}."
            ids = build_prompt_ids(engine.tokenizer, item["problem"]) + engine.tokenizer.encode(suffix, add_special_tokens=False)
            sequences.append({"id": item["id"], "token_ids": ids})
        native_lp, native_stages = [], []
        print("[numerics] native scoring and stage capture", flush=True)
        for item in sequences:
            with capture_stages(engine._model, hf=False) as stages:
                native_lp.append(engine.prompt_logprobs(item["token_ids"]))
            native_stages.append(stages)
        report["sequences"] = sequences
        report["prompts_sha256"] = hashlib.sha256(json.dumps(sequences, sort_keys=True).encode()).hexdigest()
        save()
        with torch.inference_mode():
            report["same_input_operators"] = same_input_operators(engine, native_stages[0])
        try:
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
            reduction_control = engine.prompt_logprobs(sequences[0]["token_ids"])
        finally:
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = old_bf16_reduction
        report["native_bf16_reduction_control"] = tensor_gap(torch.tensor(reduction_control), torch.tensor(native_lp[0]))
        old_chunk = engine.chunk_size
        try:
            engine.chunk_size = 16
            alternate = engine.prompt_logprobs(sequences[0]["token_ids"])
        finally:
            engine.chunk_size = old_chunk
        report["native_chunk16_vs256"] = tensor_gap(torch.tensor(alternate), torch.tensor(native_lp[0]))
        print("[numerics] loading HF reference", flush=True)
        reference = AutoModelForCausalLM.from_pretrained(engine.local_path, dtype=torch.bfloat16,
                         attn_implementation="eager").to("cuda:0").eval()
        report["weight_identity"] = compare_weights(engine._model, reference)
        report["sequences"] = sequences
        report["variants"] = {}
        variants = [
            ("hf_eager_bf16", "eager", False, False, False, False),
            ("hf_sdpa_bf16", "sdpa", False, False, False, False),
            ("hf_eager_fused_norm", "eager", True, False, False, False),
            ("hf_eager_fused_mlp", "eager", False, True, False, False),
            ("hf_eager_fused_rope", "eager", False, False, True, False),
            ("hf_sdpa_fused_all", "sdpa", True, True, True, False),
            ("hf_eager_fp32", "eager", False, False, False, True),
        ]
        for name, mode, norm, mlp, rope, fp32 in variants:
            print(f"[numerics] {name}", flush=True)
            if fp32:
                reference.float()
            cells = []
            with reference_arithmetic(reference, mode=mode, norm=norm, mlp=mlp, rope=rope):
                for i, item in enumerate(sequences):
                    ids = item["token_ids"]
                    with torch.inference_mode(), capture_stages(reference, hf=True) as stages:
                        seq = torch.tensor(ids[:-1], device="cuda:0")[None]
                        logits = reference(seq, use_cache=False).logits[0].float()
                        targets = torch.tensor(ids[1:], device="cuda:0")
                        lp = torch.log_softmax(logits, -1).gather(1, targets[:, None]).squeeze(1).cpu()
                    cell = {"id": item["id"], "lp_gap": tensor_gap(torch.tensor(native_lp[i]), lp),
                            "native_logprobs": native_lp[i], "reference_logprobs": lp.tolist(),
                            "stage_gaps": {key: tensor_gap(native_stages[i][key], stages[key]) for key in native_stages[i] if key in stages}}
                    cells.append(cell)
            report["variants"][name] = cells
            save()
            gc.collect()
        report["status"] = "completed"
        report["interpretation"] = "Diagnostic completed; no validation threshold changed and no study samples generated."
        return report
    except Exception:
        report["status"] = "failed"
        report["error"] = traceback.format_exc()
        raise
    finally:
        torch.set_float32_matmul_precision(old_precision)
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = old_bf16_reduction
        report["finished"] = time.time()
        save()
