"""Bounded image warmup and real-model wrapper validation."""

from __future__ import annotations

import io
import json
import time
import traceback
from pathlib import Path

from ssgrpo import config as C
from ssgrpo.engine.sparsespec_engine import SparseSpecEngine
from ssgrpo.results import checkpoint

SMOKE_KWARGS = {"max_num_seqs": 4, "kv_capacity": 8192, "draft_length": 8}
FACTORY = "ssgrpo.engine.sparsespec_engine:SparseSpecEngine"


def warmup() -> None:
    """Bake actual Qwen3 bf16 attention/sampling kernels into the image filesystem."""
    print("[warmup] loading step 0", flush=True)
    engine = SparseSpecEngine(**checkpoint(0), **SMOKE_KWARGS)
    prompt = engine.tokenizer.encode("The square of seven is", add_special_tokens=False)
    print("[warmup] full-attention probability path", flush=True)
    engine.prompt_logprobs(prompt)
    print("[warmup] sparse generation and verification", flush=True)
    result = engine.generate([prompt, prompt], n=2, temperature=C.ROLLOUT_TEMPERATURE, max_tokens=12)
    if sum(log.tokens_drafted for log in result.step_logs) == 0:
        raise RuntimeError("Warmup never exercised verification")
    print("[warmup] complete", flush=True)


def validate_wrapper(out_dir: str, git_sha: str, commit) -> dict:
    """Compare actual model probabilities, generate, and test both reload modes."""
    import gc

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from ssgrpo.bench.jobs import prompts_sha, write_jsonl_gz
    from ssgrpo.data import build_prompt_ids, load_rq4_heldout
    from ssgrpo.engine.interface import write_step_logs
    from ssgrpo.engine.worker import EngineClient
    from ssgrpo.reward import score_batch

    out = Path(out_dir)
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite validation output: {out}")
    out.mkdir(parents=True)
    report = {"status": "running", "kind": "wrapper-validation", "git_sha": git_sha,
              "checkpoint": checkpoint(0), "engine_kwargs": SMOKE_KWARGS,
              "gpu": torch.cuda.get_device_name(0), "torch": str(torch.__version__),
              "cuda": str(torch.version.cuda), "temperature": C.ROLLOUT_TEMPERATURE,
              "max_tokens": 256, "seed": 0, "started": time.time()}
    client = cold = None

    def save():
        (out / "meta.json").write_text(json.dumps(report, indent=2))
        commit()

    def gap(a, b):
        if len(a) != len(b) or not a:
            raise RuntimeError("Invalid scoring output lengths")
        d = [abs(x - y) for x, y in zip(a, b)]
        return {"mean": sum(d) / len(d), "max": max(d)}

    save()
    try:
        print("[validation] starting worker", flush=True)
        client = EngineClient(FACTORY, **checkpoint(0), **SMOKE_KWARGS, weight_sync="inplace")
        local0 = SparseSpecEngine._resolve(**checkpoint(0))
        tok = AutoTokenizer.from_pretrained(local0)
        items = load_rq4_heldout()[:2]
        prompts = [build_prompt_ids(tok, x["problem"]) for x in items]
        # The frozen held-out schema includes an answer, not a worked solution.
        fixed_text = "Let us work through the problem carefully. The final answer is \\boxed{" + items[0]["answer"] + "}."
        ids = prompts[0] + tok.encode(fixed_text, add_special_tokens=False)
        report.update({"prompt_ids_sha": prompts_sha(prompts), "scoring_tokens": len(ids) - 1,
                       "prompt_ids": [x["id"] for x in items]})
        print("[validation] probability parity", flush=True)
        before = client.call("prompt_logprobs", ids)
        reference = AutoModelForCausalLM.from_pretrained(local0, dtype=torch.bfloat16, attn_implementation="eager").to("cuda:0").eval()
        with torch.inference_mode():
            seq = torch.tensor(ids, device="cuda:0")[None]
            logits = reference(seq).logits[0, :-1].float()
            ref = torch.log_softmax(logits, -1).gather(1, seq[0, 1:, None]).squeeze(1).tolist()
        report["hf_bf16_parity"] = gap(before, ref)
        del reference, logits, seq
        gc.collect()
        torch.cuda.empty_cache()
        save()
        if report["hf_bf16_parity"]["mean"] >= 0.03:
            raise RuntimeError(f"Full-model probability parity failed: {report['hf_bf16_parity']}")

        print("[validation] 2 prompts x 2 samples, 256-token cap", flush=True)
        result = client.generate(prompts, 2, C.ROLLOUT_TEMPERATURE, 256)
        if len(result.rollouts) != 4 or any(not r.token_ids or len(r.token_ids) > 256 for r in result.rollouts):
            raise RuntimeError("Invalid generated response count/length")
        texts = [tok.decode(r.token_ids, skip_special_tokens=False) for r in result.rollouts]
        rewards = score_batch([(t, items[i // 2]["answer"], r.finish_reason)
                               for i, (t, r) in enumerate(zip(texts, result.rollouts))], workers=1)
        samples = [{"id": items[i // 2]["id"], "sample_idx": i % 2,
                    "finish_reason": r.finish_reason, "n_tokens": len(r.token_ids),
                    "reward": rewards[i], "resp_ids": r.token_ids}
                   for i, r in enumerate(result.rollouts)]
        write_jsonl_gz(out / "samples" / "smoke.jsonl.gz", samples)
        stream = io.StringIO()
        write_step_logs(stream, result.step_logs, run=out.name, step=0,
                        engine=result.meta["engine"], t_start=result.t_start)
        write_jsonl_gz(out / "engine_logs" / "smoke.jsonl.gz", [json.loads(line) for line in stream.getvalue().splitlines()])
        report["generation"] = {"n_samples": len(samples), "tokens": sum(len(r.token_ids) for r in result.rollouts),
            "accepted": sum(x.tokens_accepted for x in result.step_logs),
            "drafted": sum(x.tokens_drafted for x in result.step_logs),
            "seconds": result.t_end - result.t_start, "engine": result.meta,
            "text_heads": [t[:300] for t in texts]}
        save()
        print("[validation] repeated generation at T=0.65", flush=True)
        again = client.generate(prompts[:1], 1, 0.65, 32)
        if len(again.rollouts) != 1:
            raise RuntimeError("Repeated generation failed")

        print("[validation] in-place load step 100", flush=True)
        local100 = SparseSpecEngine._resolve(**checkpoint(100))
        report["inplace_load_s"] = client.load_weights(local100)
        updated = client.call("prompt_logprobs", ids)
        print("[validation] cold step-100 reference", flush=True)
        cold = EngineClient(FACTORY, model=local100, **SMOKE_KWARGS, weight_sync="reload")
        reference100 = cold.call("prompt_logprobs", ids)
        report["inplace_vs_cold"] = gap(updated, reference100)
        report["visible_update"] = gap(before, updated)
        print("[validation] disk reload back to step 0", flush=True)
        report["disk_reload_s"] = cold.load_weights(local0)
        report["disk_reload_vs_initial"] = gap(before, cold.call("prompt_logprobs", ids))
        report["weight_sync_pass"] = (report["inplace_vs_cold"]["mean"] < 1e-3
            and report["visible_update"]["mean"] > 1e-2
            and report["disk_reload_vs_initial"]["mean"] < 1e-3)
        save()
        if not report["weight_sync_pass"]:
            raise RuntimeError("Weight synchronization checks failed")
        # A small post-update rollout exercises the fresh cache lifecycle.
        client.generate(prompts[:1], 1, C.ROLLOUT_TEMPERATURE, 32)
        report["status"] = "passed"
        return report
    except Exception:
        report["status"] = "failed"
        report["error"] = traceback.format_exc()
        raise
    finally:
        if cold is not None:
            cold.close()
        if client is not None:
            client.close()
        report["finished"] = time.time()
        save()
