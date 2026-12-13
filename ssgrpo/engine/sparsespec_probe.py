"""GPU dependency/sampling checks. No model downloads and no training."""

from __future__ import annotations


def probe() -> dict:
    import json
    import tempfile
    from dataclasses import asdict
    from pathlib import Path

    import flashinfer
    import torch

    from serve.attention.backend import BatchTopKWrapper
    from serve.model.config import ModelArgs
    from serve.model.model import Attention
    from serve.sampling.fast_fused_op import triton_fused_sampling
    from serve.sampling.rejection_sampler import rejection_sample
    from ssgrpo.engine.sparsespec_build import FLASHINFER_COMMIT, PATCH_VERSION, RAFT_COMMIT, RAPIDS_CMAKE_COMMIT, SPARSESPEC_COMMIT

    torch.manual_seed(0)
    name = torch.cuda.get_device_name(0)
    if "H100" not in name:
        raise RuntimeError(f"Expected H100, received {name}")

    # Check Qwen3 normalization construction without allocating a full model.
    small = ModelArgs(hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                      num_attention_heads=2, num_key_value_heads=1, head_dim=16)
    with tempfile.TemporaryDirectory(prefix="checkpoint-") as folder:
        path = Path(folder) / "config.json"
        path.write_text(json.dumps({**asdict(small), "model_type": "qwen3"}))
        cfg = ModelArgs.from_name(str(path))
    attn = Attention(cfg)
    if attn.q_norm is None or attn.k_norm is None:
        raise RuntimeError("Missing Qwen3 query/key normalization")

    # Compilation smoke only: this container's JIT cache is ephemeral. A later
    # generation image must bake kernel warmup before timing experiments.
    topk = BatchTopKWrapper(MAX_TOTAL_VERIFY_KV_LEN=32, MAX_DRAFT_KV_LEN=8)
    del topk

    # Compare fused sampling with the same exponential noise in a torch reference.
    errors = {}
    for temperature in (0.65, 1.0):
        logits = torch.randn(4, 151936, device="cuda", dtype=torch.bfloat16)
        noise = torch.empty_like(logits, dtype=torch.float32).exponential_()
        ids, probs = triton_fused_sampling(logits, noise, temperature, 1)
        expected = torch.softmax(logits.float() / temperature, dim=-1)
        torch.testing.assert_close(probs, expected, atol=2e-6, rtol=2e-4)
        if not torch.equal(ids.long(), (expected / noise).argmax(-1)):
            raise RuntimeError(f"Fused sampler picked different tokens at T={temperature}")
        errors[str(temperature)] = float((probs - expected).abs().max().item())

    # Exercise accept/reject/recovery using deliberately different draft/target
    # distributions. This is a smoke test, not a proof of sampler correctness.
    n = 16384
    q = torch.tensor([0.8, 0.1, 0.1], device="cuda").expand(n, -1).contiguous()
    p = torch.tensor([0.2, 0.3, 0.5], device="cuda").expand(n, -1).contiguous()
    draft = torch.multinomial(q, 1).flatten().to(torch.int32)
    output = rejection_sample(draft, [1] * n, 1,
                              torch.arange(1, n + 1, device="cuda", dtype=torch.int32),
                              q, p, torch.multinomial(p, 1).to(torch.int32))
    frequency = torch.bincount(output[:, 0].long(), minlength=3).float() / n
    torch.testing.assert_close(frequency, p[0], atol=0.025, rtol=0)
    torch.cuda.synchronize()
    return {"status": "ok", "gpu": name, "torch": str(torch.__version__),
            "cuda": str(torch.version.cuda), "flashinfer": str(flashinfer.__version__),
            "sparsespec_commit": SPARSESPEC_COMMIT, "flashinfer_commit": FLASHINFER_COMMIT,
            "raft_commit": RAFT_COMMIT, "rapids_cmake_commit": RAPIDS_CMAKE_COMMIT, "patch_version": PATCH_VERSION,
            "qwen3_qk_norm": True, "topk_compiled": True,
            "sampling_max_abs_error": errors, "rejection_frequency": frequency.tolist()}
