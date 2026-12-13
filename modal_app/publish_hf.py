"""Publish the baseline checkpoints from the Modal Volume to a public Hugging Face Hub repo.

The team's Modal workspaces are separate, so the Volume `grpo-baseline` is reachable
only from A's workspace. The Hub repo is how B (and anyone else) gets the checkpoints.
One-off, already done: the Volume was deleted on 2026-11-28, so this no longer runs.

Layout: one model repo; branch `step-XXX` per export; `main` = step 100 + model card.

    modal secret create huggingface HF_TOKEN=<write token>   # once, in your own terminal
    modal run modal_app/publish_hf.py                        # CPU only, ~cents

It also checks whether step_000 is byte-identical to Qwen/Qwen3-1.7B, tensor by tensor.
"""

from __future__ import annotations

import json

import modal

app = modal.App("sparsespec-grpo-publish-hf")
image = modal.Image.debian_slim(python_version="3.12").uv_pip_install("huggingface_hub==2.5.0").env({"HF_XET_HIGH_PERFORMANCE": "1"})
vol = modal.Volume.from_name("grpo-baseline")
hf_vol = modal.Volume.from_name("hf-cache", create_if_missing=True)

RUN = "baseline-vllm-seed0"
STEPS = (0, 25, 50, 75, 100)
EVALS = {  # docs/baseline/RESULTS.md, Section 2
    0: (86.2, 34.2), 25: (88.8, 33.3), 50: (87.8, 36.2), 75: (88.0, 37.1), 100: (89.0, 39.2),
}


def _tensor_digests(path) -> dict:
    """name -> (dtype, shape, sha256 of raw bytes), read straight from the safetensors layout."""
    import hashlib
    import struct

    out = {}
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        base = 8 + n
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            a, b = meta["data_offsets"]
            f.seek(base + a)
            h, left = hashlib.sha256(), b - a
            while left:
                chunk = f.read(min(left, 1 << 26))
                h.update(chunk)
                left -= len(chunk)
            out[name] = (meta["dtype"], tuple(meta["shape"]), h.hexdigest())
    return out


def _compare_step0(export_dir) -> dict:
    from pathlib import Path

    from huggingface_hub import snapshot_download

    base = Path(snapshot_download("Qwen/Qwen3-1.7B", allow_patterns=["*.safetensors", "config.json"]))
    ours = _tensor_digests(Path(export_dir) / "model.safetensors")
    theirs = {}
    for p in sorted(base.glob("*.safetensors")):
        theirs.update(_tensor_digests(p))
    common = sorted(set(ours) & set(theirs))
    diff = [k for k in common if ours[k] != theirs[k]]
    return {
        "n_ours": len(ours),
        "n_base": len(theirs),
        "only_ours": sorted(set(ours) - set(theirs)),
        "only_base": sorted(set(theirs) - set(ours)),
        "n_common": len(common),
        "n_differ": len(diff),
        "differ_examples": diff[:10],
        "identical_on_common": not diff,
    }


def _model_card(repo_id: str) -> str:
    rows = "\n".join(f"| `step-{k:03d}` | {k} | {EVALS[k][0]}% | {EVALS[k][1]}% |" for k in STEPS)
    return f"""---
license: apache-2.0
base_model: Qwen/Qwen3-1.7B
library_name: transformers
pipeline_tag: text-generation
tags: [grpo, reinforcement-learning, math, research-checkpoint]
---

# Qwen3-1.7B GRPO baseline checkpoints (vLLM rollouts, MATH L3–5)

Research checkpoints from the vLLM baseline arm of a study on speculative decoding for GRPO rollouts.
Each branch is one checkpoint of the same 100-step run; `main` holds step 100.

| Branch | GRPO step | MATH-500 pass@1 | AIME24 avg@8 |
| --- | --- | --- | --- |
{rows}

Evals: thinking mode, T=0.6, top_p=0.95, top_k=20, max 16,384 new tokens.

## Load

```python
from vllm import LLM
llm = LLM(model="{repo_id}", revision="step-050", dtype="bfloat16")

from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained("{repo_id}", revision="step-050", torch_dtype="bfloat16")
```

## Training setup

- Base: `Qwen/Qwen3-1.7B`, thinking mode (`enable_thinking=True`).
- Data: MATH train, levels 3–5 (`EleutherAI/hendrycks_math`), prompts ≤ 1,024 tokens, fixed seed-0 order.
- GRPO: 16 prompts × 8 samples per step, rollouts with pure sampling (T=1.0, top_p=1.0, top_k=-1), max 16,384 response tokens.
- Reward: 1 if the final `\\boxed{{}}` after `</think>` matches the reference (math-verify), else 0; truncated → 0.
- Loss: group-normalized advantages, token-mean, no KL term. AdamW, lr 1e-6, grad clip 1.0, fp32 master weights; exported as bf16.
- Rollout engine: vLLM 0.33.0 on H100.

`step-000` is the base model written through the same bf16 export path.
"""


@app.function(image=image, volumes={"/vol": vol.with_mount_options(read_only=True), "/root/.cache/huggingface": hf_vol},
              secrets=[modal.Secret.from_name("huggingface")], cpu=4, memory=16384, timeout=3 * 3600, scaledown_window=2)
def publish(repo_name: str = "qwen3-1.7b-grpo-math-baseline", private: bool = False) -> dict:
    from pathlib import Path

    from huggingface_hub import HfApi

    root = Path("/vol/runs") / RUN / "exports"
    out = {"step0_vs_base": _compare_step0(root / "step_000")}
    print("[compare] " + json.dumps(out["step0_vs_base"]))

    api = HfApi()
    user = api.whoami()["name"]
    repo_id = f"{user}/{repo_name}"
    api.create_repo(repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_file(path_or_fileobj=_model_card(repo_id).encode(), path_in_repo="README.md", repo_id=repo_id,
                    commit_message="Model card")
    api.upload_folder(folder_path=str(root / "step_100"), repo_id=repo_id, commit_message="step 100 (main)")
    for k in STEPS:
        branch = f"step-{k:03d}"
        api.create_branch(repo_id, branch=branch, exist_ok=True)
        api.upload_folder(folder_path=str(root / f"step_{k:03d}"), repo_id=repo_id, revision=branch,
                          commit_message=f"{RUN} step {k}")
        print(f"[upload] {repo_id}@{branch}")
    out.update(repo_id=repo_id, branches=[f"step-{k:03d}" for k in STEPS])
    return out


@app.local_entrypoint()
def main(repo_name: str = "qwen3-1.7b-grpo-math-baseline"):
    print(json.dumps(publish.remote(repo_name=repo_name), indent=2))
