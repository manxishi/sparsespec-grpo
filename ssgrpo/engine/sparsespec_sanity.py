"""B's full first-training-batch sanity check through the shared harness.

This records quality and structural checks, not a performance/equivalence claim.
"""

from __future__ import annotations

import json
import time
import traceback
from pathlib import Path

from ssgrpo import config as C
from ssgrpo.bench.jobs import GenJob, load_meta, prompts_sha, read_jsonl_gz, run_gen_jobs, save_meta

FACTORY = "ssgrpo.engine.sparsespec_engine:SparseSpecEngine"
LABEL = "train-step1"


def sanity_job(run: str, *, kv_capacity: int | None = None, kv_cache: str | None = None,
               legacy: bool = False) -> GenJob:
    """legacy=True pins the adapter-4 mode of the v1/v2, capacity and full-cache sanity runs."""
    from ssgrpo.engine.sparsespec_engine import LEGACY_KWARGS

    engine_kwargs = {"max_num_seqs": C.ROLLOUTS_PER_STEP, **(LEGACY_KWARGS if legacy else {})}
    if kv_capacity is not None:
        engine_kwargs["kv_capacity"] = kv_capacity
    if kv_cache is not None:
        engine_kwargs["kv_cache"] = kv_cache
    return GenJob(run=run, label=LABEL, ckpt=0, prompts="train_step:1",
                  n=C.SAMPLES_PER_PROMPT, max_tokens=C.MAX_RESPONSE_TOKENS,
                  temperature=C.ROLLOUT_TEMPERATURE, seed=0, log_step=1,
                  engine_kwargs=engine_kwargs, save_resp_ids=True)


def validate_samples(samples: list[dict], items: list[dict], eos_ids: set[int],
                     *, n: int, max_tokens: int) -> dict:
    """Check prompt-major identity, stop/cap rules, and raw token bookkeeping."""
    if len(samples) != len(items) * n or not samples:
        raise ValueError("Wrong sample count")
    for k, sample in enumerate(samples):
        ids = sample["resp_ids"]
        if sample["id"] != items[k // n]["id"] or sample["sample_idx"] != k % n:
            raise ValueError("Samples are not prompt-major")
        if not 0 < len(ids) <= max_tokens or sample["n_tokens"] != len(ids):
            raise ValueError("Invalid response length")
        if any(type(token) is not int or token < 0 for token in ids):
            raise ValueError("Invalid response token ids")
        if any(token in eos_ids for token in ids[:-1]):
            raise ValueError("Output continues after EOS")
        reason = sample["finish_reason"]
        if reason == "stop":
            if ids[-1] not in eos_ids:
                raise ValueError("Stopped response has no final EOS")
        elif reason == "length":
            if len(ids) != max_tokens or ids[-1] in eos_ids:
                raise ValueError("Length finish disagrees with cap/EOS")
        else:
            raise ValueError("Unknown finish reason")
        if sample["reward"] not in (0.0, 1.0):
            raise ValueError("Invalid binary math reward")
    return {"n_samples": len(samples), "tokens_total": sum(s["n_tokens"] for s in samples),
            "stop_count": sum(s["finish_reason"] == "stop" for s in samples),
            "length_count": sum(s["finish_reason"] == "length" for s in samples)}


def acceptance_report(logs: list[dict], kv_cache: str | None) -> dict:
    """Speculative modes must verify drafts; the full-cache control must not draft at all."""
    drafted = sum(line.get("tokens_drafted") or 0 for line in logs)
    accepted = sum(line.get("tokens_accepted") or 0 for line in logs)
    if kv_cache == "full":
        if drafted or accepted:
            raise RuntimeError("Full-cache control unexpectedly drafted tokens")
        return {"drafted": 0, "accepted": 0, "ratio": None}
    if not drafted or not 0 <= accepted <= drafted:
        raise RuntimeError("Missing or invalid speculative acceptance counts")
    return {"drafted": drafted, "accepted": accepted, "ratio": accepted / drafted}


def run_sanity(out_dir: str, git_sha: str, image_id: str, reference_meta: str, commit,
               *, kv_capacity: int | None = None, kv_cache: str | None = None,
               legacy: bool = False, entrypoint: str = "sanity") -> dict:
    from transformers import AutoTokenizer

    from ssgrpo.bench.prompts import resolve
    from ssgrpo.grpo_loop import env_info
    from ssgrpo.results import checkpoint

    root = Path(out_dir)
    # An existing attempt is evidence; never retry by overwriting it.
    root.mkdir(parents=True, exist_ok=False)
    job = sanity_job(root.name, kv_capacity=kv_capacity, kv_cache=kv_cache, legacy=legacy)
    report = {"status": "running", "kind": "full-128-response-sanity", "git_sha": git_sha,
              "base_image": image_id, "started": time.time(), "gpu_requested": "H100!",
              "kv_cache": kv_cache or "sparse",
              "command": f"modal run --detach modal_app/sparsespec.py::{entrypoint} --run {root.name}",
              "sampling": {"temperature": C.ROLLOUT_TEMPERATURE, "top_p": C.ROLLOUT_TOP_P,
                           "top_k": C.ROLLOUT_TOP_K, "max_tokens": C.MAX_RESPONSE_TOKENS},
              "legacy_adapter4_mode": legacy,
              "interpretation": "Sanity check of one batch: quality and structure, plus a single-run speed observation."}

    def persist():
        meta = load_meta(root)
        meta.update(report)
        save_meta(root, meta)
        commit()

    persist()
    try:
        spec = checkpoint(0)
        tok = AutoTokenizer.from_pretrained(spec["model"], revision=spec["revision"])
        items = resolve(job.prompts, tok)
        if len(items) != C.PROMPTS_PER_STEP:
            raise RuntimeError("First training batch has the wrong prompt count")
        reference = json.loads(Path(reference_meta).read_text())["labels"][LABEL]
        fingerprint = prompts_sha([item["prompt_ids"] for item in items])
        if fingerprint != reference["prompts_sha"]:
            raise RuntimeError("Prompt token ids differ from the vLLM first batch")
        (root / "prompts.json").write_text(json.dumps(items, indent=2))
        report["prompts_sha"] = fingerprint
        report["baseline_summary"] = reference["summary"]
        env = env_info(("datasets",), gpu_pin="H100!", git_sha=git_sha)
        persist()
        # The shared runner owns EngineClient and closes it in a finally block.
        run_gen_jobs([job], root.parent, factory=FACTORY, tokenizer=tok,
                     commit=commit, env=env, reward_workers=4)
        meta = load_meta(root)
        label = meta["labels"][LABEL]
        if label["prompts_sha"] != fingerprint or label["engine_job_index"] != 0:
            raise RuntimeError("Harness inputs or fresh-engine seed changed")
        samples = read_jsonl_gz(root / "samples" / f"{LABEL}.jsonl.gz")
        eos_ids = {tok.get_vocab()[t] for t in ("<|im_end|>", "<|endoftext|>")}
        report["structural_checks"] = validate_samples(samples, items, eos_ids, n=job.n, max_tokens=job.max_tokens)
        logs = read_jsonl_gz(root / "engine_logs" / f"{LABEL}.jsonl.gz")
        if sum(line["tokens_emitted"] for line in logs) != report["structural_checks"]["tokens_total"]:
            raise RuntimeError("Logged emitted tokens differ from saved responses")
        if label["engine_meta"]["kv_cache"] != (kv_cache or "sparse"):
            raise RuntimeError("Engine ran a different cache mode than requested")
        report["draft_acceptance"] = acceptance_report(logs, kv_cache)
        keys = ("reward/mean", "len/mean", "len/truncation_rate")
        report["quality_delta_vs_baseline"] = {key: label["summary"][key] - reference["summary"][key] for key in keys}
        # One complete response per prompt, plus the longest; no cherry-picked reward filter.
        selected = sorted(set(range(0, len(samples), job.n)) | {max(range(len(samples)), key=lambda k: samples[k]["n_tokens"])})
        previews = [{**{key: samples[k][key] for key in ("id", "sample_idx", "reward", "finish_reason", "n_tokens")},
                     "gold": items[k // job.n]["answer"],
                     "text": tok.decode(samples[k]["resp_ids"], skip_special_tokens=False)} for k in selected]
        (root / "response_previews.json").write_text(json.dumps(previews, indent=2))
        report["status"] = "completed"
        report["quality_review"] = "Pending human/agent reading; no arbitrary reward threshold or equivalence conclusion."
    except Exception:
        report["status"], report["error"] = "failed", traceback.format_exc()
        raise
    finally:
        report["finished"] = time.time()
        persist()
    return load_meta(root)
