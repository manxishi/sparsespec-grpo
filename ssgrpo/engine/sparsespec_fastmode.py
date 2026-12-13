"""H100 validation of the adapter at the baseline's settings (graphs, async, open admission).

Three questions, each answered with small bounded generations:

1. Do CUDA graphs + async scheduling sample from the same model as the old eager,
   synchronous path?  Every response is re-scored by the engine's own eager
   full-attention ``prompt_logprobs``; the mean negative log-likelihood (NLL) per
   token of a response set estimates the model's entropy, and corrupted KV or
   stale inputs would push it far up.
2. Does parking requests on the host under memory pressure stay correct while
   forwards run asynchronously?  Same check with a pool too small for the batch.
3. Does in-place weight sync, which now keeps the pool and its captured graphs,
   really generate from the new weights?  Load a deliberately different
   checkpoint in place and compare with a cold engine on the same files.

These are corruption smoke checks with a coarse tolerance, not the RQ4
equivalence test.
"""

from __future__ import annotations

import gc
import json
import shutil
import time
import traceback
from pathlib import Path

from ssgrpo import config as C

COMMON = {"max_num_seqs": 8, "max_model_len": 2048, "chunk_size": 64}
# reference = the adapter-4 mode that the earlier validation covered.
CONFIGS = {
    "reference": {"cuda_graphs": False, "async_cpu": False, "reserve": "cap", "kv_capacity": 32768},
    "fast": {"kv_capacity": 32768},
    "fast-pressure": {"kv_capacity": 4096},  # 8 live requests x ~1.2K tokens do not fit: parking is forced
}
MODES = ("sparse", "full")
N_PROMPTS, N_SAMPLES, MAX_TOKENS = 4, 4, 1024
NLL_TOLERANCE = 0.08  # nats/token between response sets of 16 x <=1,024 tokens
# v1 halved the final norm gain (flatter logits). That made each response either stay
# coherent (~0.3 nats/token) or collapse into noise (~10), so a 16-response mean could
# not be compared (in-place 2.26 vs cold 3.53 with 3 and 6 collapsed responses). Doubling
# the gain sharpens every response instead: sampling becomes nearly greedy.
PERTURB_KEY, PERTURB_SCALE, PERTURB_TOKENS = "model.norm.weight", 2.0, 256


def check_rollouts(rollouts, expected: int, max_tokens: int, eos_ids: set[int]) -> dict:
    if len(rollouts) != expected:
        raise ValueError("Wrong response count")
    for rollout in rollouts:
        ids = rollout.token_ids
        if not 0 < len(ids) <= max_tokens or any(type(t) is not int or t < 0 for t in ids):
            raise ValueError("Invalid response tokens")
        if any(t in eos_ids for t in ids[:-1]):
            raise ValueError("Output continues after EOS")
        stopped = ids[-1] in eos_ids
        if rollout.finish_reason != ("stop" if stopped else "length") or (not stopped and len(ids) != max_tokens):
            raise ValueError("Finish reason disagrees with EOS/cap")
    return {"n": len(rollouts), "tokens": sum(len(r.token_ids) for r in rollouts),
            "stop_count": sum(r.finish_reason == "stop" for r in rollouts)}


def nll_summary(per_sequence: list[tuple[float, int]]) -> dict:
    """per_sequence: (summed NLL, tokens) for each response."""
    tokens = sum(n for _, n in per_sequence)
    if not per_sequence or tokens <= 0 or any(n <= 0 for _, n in per_sequence):
        raise ValueError("No scored tokens")
    return {"nll_per_token": sum(total for total, _ in per_sequence) / tokens, "tokens": tokens,
            "per_sequence": [total / n for total, n in per_sequence]}


def compare_nll(a: dict, b: dict, tolerance: float) -> dict:
    gap = a["nll_per_token"] - b["nll_per_token"]
    return {"gap": gap, "tolerance": tolerance, "pass": abs(gap) < tolerance}


def perturb_checkpoint(source: str, target: str) -> dict:
    """Copy an HF checkpoint with the final norm gain scaled: logits scale, like sampling at T=1/scale."""
    from safetensors.torch import load_file, save_file

    out = Path(target)
    out.mkdir(parents=True)
    changed = 0
    for path in sorted(Path(source).iterdir()):
        if path.suffix == ".safetensors":
            tensors = load_file(str(path))
            if PERTURB_KEY in tensors:
                tensors[PERTURB_KEY] = (tensors[PERTURB_KEY].float() * PERTURB_SCALE).to(tensors[PERTURB_KEY].dtype)
                changed += 1
            save_file(tensors, str(out / path.name), metadata={"format": "pt"})
        elif path.is_file():
            shutil.copy(path, out / path.name)
    if changed != 1:
        raise RuntimeError(f"Expected exactly one tensor named {PERTURB_KEY}; found {changed}")
    return {"key": PERTURB_KEY, "scale": PERTURB_SCALE}


def freshness_checks(stale: list[float], inplace: list[float], cold: list[float],
                     acceptance_inplace: float | None, acceptance_cold: float | None) -> dict:
    """Did graph-based generation after an in-place sync use the new (sharper) weights?

    Per-response NLL per token, all scored with the NEW weights:
      stale    the pre-update responses (first tokens): exactly what graphs still
               reading the old weights would produce;
      inplace  responses generated through the kept graphs after the sync;
      cold     responses from an engine started on the new files.
    Medians, because single responses vary a lot. The test only counts if the stale
    signature is clearly separated from cold; then in-place must sit on cold's side.
    Rejection sampling hides a stale DRAFT pass (samples stay exact, acceptance drops),
    so draft acceptance must also agree.
    """
    from statistics import median

    s, i, c = median(stale), median(inplace), median(cold)
    gap = None if acceptance_inplace is None or acceptance_cold is None else abs(acceptance_inplace - acceptance_cold)
    result = {"median_nll": {"stale_signature": s, "inplace": i, "cold": c},
              "conclusive": s > 1.5 * c, "closer_to_cold": i < (s + c) / 2,
              "acceptance": {"inplace": acceptance_inplace, "cold": acceptance_cold, "gap": gap},
              "acceptance_ok": gap is None or gap < 0.05}
    result["pass"] = bool(result["conclusive"] and result["closer_to_cold"] and result["acceptance_ok"])
    return result


PROBE_LENGTHS = (5, 8, 20, 32, 60, 64)  # prefill sizes: padded to, or exactly at, a captured graph size


def probe_graph_and_eager(engine, token_ids: list[int]) -> dict:
    """One prefill forward of the same tokens through a captured CUDA graph, then eagerly.

    Deterministic (no sampling): returns the log-probability each path assigns to the
    next token at every position. Uses the engine's own pool, cache class and wrapper,
    i.e. exactly the graphs that generation replays.
    """
    import torch
    from serve.request.request import Request
    from serve.scheduler.scheduler import BaseScheduler
    from serve.scheduler.spec_scheduler import SpecScheduler

    if not engine.cuda_graphs or len(token_ids) < 2:
        raise ValueError("Probe needs captured graphs and at least two tokens")
    pool, wrapper = engine._pool, engine._wrapped
    if pool.num_free_pages != pool.capacity or pool.phase != 0:
        raise RuntimeError("Probe needs an idle pool")
    parent = BaseScheduler if engine.kv_cache == "full" else SpecScheduler
    probe_type = type("ProbeScheduler", (parent,), {"is_request_complete": lambda self, request, check_idx=-1: False})
    args = {**engine._scheduler_args(1, C.ROLLOUT_TEMPERATURE, async_cpu=False), "chunk_size": len(token_ids)}
    scheduler = probe_type(pool, wrapper, **args)
    request = Request(list(token_ids), desired_output_length=1)
    request.request_id = 0
    request.attach_kv_pool(pool)
    targets = torch.tensor(token_ids[1:], device="cuda:0")

    def target_logprobs(logits):
        rows = logits[:len(token_ids) - 1].float()
        return torch.log_softmax(rows, dim=-1).gather(1, targets[:, None]).squeeze(1).tolist()

    try:
        with torch.inference_mode():
            scheduler.add_request(request)
            _, device = scheduler.prepare_forward_inputs()
            captured = wrapper.num_captured_tokens
            wrapper.register_input(**device)
            graph = target_logprobs(wrapper(**device))
            used_graph = wrapper.num_captured_tokens - captured == len(token_ids)
            wrapper.register_input(**device)  # same inputs, same KV positions: the append is idempotent
            eager = target_logprobs(wrapper.eager_runner(**device))
            torch.cuda.synchronize()
    finally:
        scheduler.active_requests = []
        request.retire()
        del scheduler, request
        gc.collect()
        torch.cuda.synchronize()
    if pool.num_free_pages != pool.capacity or pool.phase != 0:
        raise RuntimeError("Probe left KV pool state behind")
    if not used_graph:
        raise RuntimeError(f"Probe of {len(token_ids)} tokens did not replay a captured graph")
    return {"graph": graph, "eager": eager}


def mean_abs_gap(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        raise ValueError("Cannot compare different-length score lists")
    return sum(abs(x - y) for x, y in zip(a, b)) / len(a)


def graph_sync_checks(before: dict, after: dict, cold: dict, reference: dict | None = None) -> dict:
    """Shared weight-sync thresholds (in-place reload vs a cold engine: mean abs logprob diff < 1e-3 and mean change > 1e-2), applied to the graph path.

    before/after/cold map a probe length to {"graph": [...], "eager": [...]} taken before
    the in-place sync, after it on the same engine, and on a cold engine from the new files.
    Each path is compared with the SAME path on the cold engine: stale graphs would leave
    after.graph equal to before.graph and away from cold.graph.

    Graph and eager are not compared with each other for pass/fail. v1 of this check did,
    and found they differ by 0.03-0.08 on 20-60 token prefills in every engine, synced or
    not: a padded graph batch takes different bf16 kernel paths than the eager batch. That
    gap is recorded, and judged against an fp32 reference when one is supplied.
    """
    result = {}
    for length in before:
        cell = {"graph_vs_cold_graph": mean_abs_gap(after[length]["graph"], cold[length]["graph"]),
                "eager_vs_cold_eager": mean_abs_gap(after[length]["eager"], cold[length]["eager"]),
                "graph_change": mean_abs_gap(after[length]["graph"], before[length]["graph"]),
                "eager_change": mean_abs_gap(after[length]["eager"], before[length]["eager"]),
                "graph_vs_eager_before": mean_abs_gap(before[length]["graph"], before[length]["eager"]),
                "graph_vs_eager_after": mean_abs_gap(after[length]["graph"], after[length]["eager"])}
        if reference is not None:
            cell["graph_vs_fp32"] = mean_abs_gap(cold[length]["graph"], reference[length])
            cell["eager_vs_fp32"] = mean_abs_gap(cold[length]["eager"], reference[length])
        result[str(length)] = cell
    cells = list(result.values())
    summary = {"graph_vs_cold_graph": max(c["graph_vs_cold_graph"] for c in cells),
               "eager_vs_cold_eager": max(c["eager_vs_cold_eager"] for c in cells),
               "graph_change": min(c["graph_change"] for c in cells),
               "graph_vs_eager": max(c["graph_vs_eager_after"] for c in cells)}
    summary["pass"] = bool(summary["graph_vs_cold_graph"] < 1e-3 and summary["eager_vs_cold_eager"] < 1e-3
                           and summary["graph_change"] > 1e-2)
    out = {"per_length": result, "worst": summary, "pass": summary["pass"]}
    if reference is not None:
        # Informational: is the graph path any further from exact arithmetic than the eager path?
        out["numerics"] = {"graph_vs_fp32": max(c["graph_vs_fp32"] for c in cells),
                           "eager_vs_fp32": max(c["eager_vs_fp32"] for c in cells)}
        out["numerics"]["graph_no_worse_than_eager"] = (
            out["numerics"]["graph_vs_fp32"] <= 1.5 * out["numerics"]["eager_vs_fp32"] + 0.01)
    return out


def fp32_target_logprobs(path: str, token_ids: list[int]) -> list[float]:
    """Next-token logprobs from the stock HF model in fp32: the arithmetic the bf16 engines approximate."""
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).to("cuda:0").eval()
    try:
        with torch.inference_mode():
            logits = model(torch.tensor([token_ids], device="cuda:0")).logits[0, :-1].float()
            targets = torch.tensor(token_ids[1:], device="cuda:0")
            return torch.log_softmax(logits, dim=-1).gather(1, targets[:, None]).squeeze(1).tolist()
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()


def run_graph_sync(out_dir: str, git_sha: str, image_id: str, commit, *, new_step: int = 100) -> dict:
    """In-place sync from step 0 to a trained checkpoint (every trained tensor differs),
    compared on logits through the kept graphs. No sampling."""
    import torch

    from ssgrpo.data import build_prompt_ids, load_rq4_heldout
    from ssgrpo.engine.sparsespec_engine import SparseSpecEngine
    from ssgrpo.results import checkpoint

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    config = {**COMMON, **CONFIGS["fast"], "kv_cache": "sparse", "seed": 0}
    report = {"status": "running", "kind": "graph-weight-sync", "git_sha": git_sha, "base_image": image_id,
              "started": time.time(), "old": checkpoint(0), "new": checkpoint(new_step), "engine_kwargs": config,
              "probe_lengths": PROBE_LENGTHS, "gpu": torch.cuda.get_device_name(0),
              "criterion": "after sync, graph vs cold graph < 1e-3 and eager vs cold eager < 1e-3; graph change "
                           "> 1e-2 (mean abs next-token logprob gap). Graph-vs-eager and fp32 gaps are informational."}

    def save():
        (out / "meta.json").write_text(json.dumps(report, indent=2))
        commit()

    save()
    try:
        engine = SparseSpecEngine(**checkpoint(0), weight_sync="inplace", **config)
        # A response-like continuation gives the trained checkpoint something to disagree about.
        text = " Let us think step by step. First, compute the total cost, then divide by the yearly savings."
        ids = build_prompt_ids(engine.tokenizer, load_rq4_heldout()[0]["problem"])
        ids = ids + engine.tokenizer.encode(text, add_special_tokens=False)
        probes = {n: ids[-n:] for n in PROBE_LENGTHS}
        report["graph_sizes"] = engine._metadata()["graph_sizes"]
        before = {n: probe_graph_and_eager(engine, tokens) for n, tokens in probes.items()}
        new_path = SparseSpecEngine._resolve(**checkpoint(new_step))
        kept = (id(engine._wrapped), id(engine._pool))
        report["load_s"] = engine.load_weights(new_path)
        report["pool_and_graphs_kept"] = kept == (id(engine._wrapped), id(engine._pool))
        after = {n: probe_graph_and_eager(engine, tokens) for n, tokens in probes.items()}
        # The kept graphs must also still generate: a short rollout through them.
        rollout = engine.generate([ids[:-len(engine.tokenizer.encode(text, add_special_tokens=False))]], 2,
                                  C.ROLLOUT_TEMPERATURE, 64)
        report["post_sync_generation"] = {"graph_tokens": rollout.meta["graph_tokens"],
                                          "tokens": [len(r.token_ids) for r in rollout.rollouts]}
        report["probes"] = {"before": before, "after": after}
        save()
        engine = None
        gc.collect()
        torch.cuda.empty_cache()
        cold_engine = SparseSpecEngine(model=new_path, **config)
        cold = {n: probe_graph_and_eager(cold_engine, tokens) for n, tokens in probes.items()}
        report["probes"]["cold"] = cold
        save()
        cold_engine = None
        gc.collect()
        torch.cuda.empty_cache()
        reference = {n: fp32_target_logprobs(new_path, tokens) for n, tokens in probes.items()}
        report["probes"]["fp32_reference"] = reference
        report["checks"] = graph_sync_checks(before, after, cold, reference)
        save()
        if not (report["checks"]["pass"] and report["pool_and_graphs_kept"]
                and report["post_sync_generation"]["graph_tokens"]["captured"] > 0):
            raise RuntimeError("Captured graphs did not follow the in-place weight sync")
        report["status"] = "passed"
        return report
    except Exception:
        report["status"], report["error"] = "failed", traceback.format_exc()
        raise
    finally:
        report["finished"] = time.time()
        save()


def run_fast_validation(out_dir: str, git_sha: str, image_id: str, commit, *,
                        modes=MODES, config_names=tuple(CONFIGS)) -> dict:
    import torch

    from ssgrpo.bench.jobs import prompts_sha, write_jsonl_gz
    from ssgrpo.data import build_prompt_ids, load_rq4_heldout
    from ssgrpo.engine.sparsespec_engine import SparseSpecEngine
    from ssgrpo.results import checkpoint

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    report = {"status": "running", "kind": "fast-mode-validation", "git_sha": git_sha, "base_image": image_id,
              "checkpoint": checkpoint(0), "started": time.time(), "gpu": torch.cuda.get_device_name(0),
              "torch": str(torch.__version__), "seed": 0, "common": COMMON,
              "configs": {name: CONFIGS[name] for name in config_names}, "modes_run": list(modes),
              "n_prompts": N_PROMPTS, "n": N_SAMPLES, "max_tokens": MAX_TOKENS,
              "temperature": C.ROLLOUT_TEMPERATURE, "nll_tolerance": NLL_TOLERANCE, "modes": {},
              "interpretation": "Corruption smoke checks with a coarse tolerance; not an RQ4 equivalence result."}

    def save():
        (out / "meta.json").write_text(json.dumps(report, indent=2))
        commit()

    def release():
        gc.collect()
        torch.cuda.empty_cache()

    def score(engine, prompts, responses):
        """(summed NLL, tokens) of each response under the engine's current weights, eager full attention."""
        scored = []
        for k, ids in enumerate(responses):
            prompt = prompts[k // N_SAMPLES]
            logprobs = engine.prompt_logprobs(prompt + ids)[len(prompt) - 1:]
            if len(logprobs) != len(ids):
                raise RuntimeError("Scored length differs from the response")
            scored.append((-sum(logprobs), len(logprobs)))
        return scored

    def generate_and_score(engine, prompts, label, max_tokens):
        result = engine.generate(prompts, N_SAMPLES, C.ROLLOUT_TEMPERATURE, max_tokens)
        cell = check_rollouts(result.rollouts, len(prompts) * N_SAMPLES, max_tokens, engine.eos_ids)
        scored = score(engine, prompts, [rollout.token_ids for rollout in result.rollouts])
        cell.update(nll=nll_summary(scored), admission=result.meta["admission"], graph_tokens=result.meta["graph_tokens"],
                    engine=result.meta, rollout_s=result.t_end - result.t_start,
                    iterations=len(result.step_logs),
                    drafted=sum(log.tokens_drafted or 0 for log in result.step_logs),
                    accepted=sum(log.tokens_accepted or 0 for log in result.step_logs))
        cell["acceptance"] = cell["accepted"] / cell["drafted"] if cell["drafted"] else None
        write_jsonl_gz(out / "samples" / f"{label}.jsonl.gz", [
            {"prompt_idx": k // N_SAMPLES, "sample_idx": k % N_SAMPLES, "resp_ids": r.token_ids,
             "n_tokens": len(r.token_ids), "finish_reason": r.finish_reason,
             "self_nll_per_token": scored[k][0] / scored[k][1]} for k, r in enumerate(result.rollouts)])
        return cell, [rollout.token_ids for rollout in result.rollouts]

    save()
    try:
        tok = None
        for mode in modes:
            record = {"sets": {}, "checks": {}}
            report["modes"][mode] = record
            for name in config_names:
                extra = CONFIGS[name]
                print(f"[fast] {mode}/{name}", flush=True)
                engine = SparseSpecEngine(**checkpoint(0), kv_cache=mode, seed=0, weight_sync="inplace",
                                          **COMMON, **extra)
                if tok is None:
                    tok = engine.tokenizer
                    prompts = [build_prompt_ids(tok, item["problem"]) for item in load_rq4_heldout()[:N_PROMPTS]]
                    report["prompts_sha"] = prompts_sha(prompts)
                cell, responses = generate_and_score(engine, prompts, f"{mode}-{name}", MAX_TOKENS)
                record["sets"][name] = cell
                save()
                fast = name != "reference"
                if fast and not (cell["engine"]["cuda_graphs"] and cell["engine"]["async_cpu"]
                                 and cell["graph_tokens"]["captured"] > 0):
                    raise RuntimeError(f"{mode}/{name} did not run through captured graphs with async scheduling")
                if not fast and cell["graph_tokens"]["captured"] != 0:
                    raise RuntimeError("Reference set unexpectedly used CUDA graphs")
                stats = cell["admission"]
                if name == "fast-pressure" and (stats["offload_pages"] <= 0 or stats["restore_pages"] != stats["offload_pages"]
                                                or (mode != "full" and stats["spec_restores"] <= 0)):
                    raise RuntimeError(f"{mode}/{name} did not park and restore requests under pressure")
                if name == "fast" and mode == "sparse":
                    # Question 3. The engine has just produced the "fast" set from step-0 weights.
                    print("[fast] in-place weight freshness", flush=True)
                    perturbed = "/tmp/perturbed-checkpoint"
                    shutil.rmtree(perturbed, ignore_errors=True)
                    fresh = {"perturbation": perturb_checkpoint(engine.local_path, perturbed)}
                    kept = (id(engine._wrapped), id(engine._pool))
                    fresh["load_s"] = engine.load_weights(perturbed)
                    fresh["pool_and_graphs_kept"] = kept == (id(engine._wrapped), id(engine._pool))
                    # What stale graphs would produce: the pre-update responses, scored with the new weights.
                    stale = score(engine, prompts, [ids[:PERTURB_TOKENS] for ids in responses])
                    fresh["stale_signature_per_sequence"] = [total / n for total, n in stale]
                    fresh["inplace"], _ = generate_and_score(engine, prompts, "sparse-perturbed-inplace", PERTURB_TOKENS)
                    fresh["graphs_used_after_sync"] = fresh["inplace"]["graph_tokens"]["captured"] > 0
                    record["weight_freshness"] = fresh
                    save()
                    engine = None
                    release()
                    engine = SparseSpecEngine(model=perturbed, kv_cache=mode, seed=0, **COMMON, **extra)
                    fresh["cold"], _ = generate_and_score(engine, prompts, "sparse-perturbed-cold", PERTURB_TOKENS)
                    fresh["checks"] = freshness_checks(fresh["stale_signature_per_sequence"],
                                                       fresh["inplace"]["nll"]["per_sequence"],
                                                       fresh["cold"]["nll"]["per_sequence"],
                                                       fresh["inplace"]["acceptance"], fresh["cold"]["acceptance"])
                    fresh["pass"] = bool(fresh["pool_and_graphs_kept"] and fresh["graphs_used_after_sync"]
                                         and fresh["checks"]["pass"])
                    save()
                engine = None
                release()
            if "reference" not in record["sets"]:
                continue  # freshness-only run
            reference = record["sets"]["reference"]["nll"]
            # vLLM's common scorer gives 0.15-0.39 nats/token on these prompts.
            record["checks"]["reference_plausible"] = {"nll_per_token": reference["nll_per_token"],
                                                       "pass": 0.1 < reference["nll_per_token"] < 0.6}
            for name in [n for n in ("fast", "fast-pressure") if n in record["sets"]]:
                check = compare_nll(record["sets"][name]["nll"], reference, NLL_TOLERANCE)
                # A few corrupted pages barely move a set mean, so also record the worst
                # single response and (speculative modes) the draft acceptance.
                check["worst_sequence_nll"] = max(record["sets"][name]["nll"]["per_sequence"])
                check["reference_worst_sequence_nll"] = max(reference["per_sequence"])
                for key in (name, "reference"):
                    check[f"{key}_acceptance"] = record["sets"][key]["acceptance"]
                record["checks"][name] = check
            save()
        # Judge only after every set has run, so one failure does not hide the rest.
        failures = [f"{mode}/{name}" for mode, record in report["modes"].items()
                    for name, check in record["checks"].items() if not check["pass"]]
        failures += [f"{mode}/weight_freshness" for mode, record in report["modes"].items()
                     if "weight_freshness" in record and not record["weight_freshness"]["pass"]]
        report["failures"] = failures
        if failures:
            raise RuntimeError(f"Fast-mode validation failed: {failures}")
        report["status"] = "passed"
        return report
    except Exception:
        report["status"], report["error"] = "failed", traceback.format_exc()
        raise
    finally:
        report["finished"] = time.time()
        save()


# ---------------------------------------------------------------- parking at training scale
SCALE_POOLS = {"roomy": 524288, "tight": 196608}  # tokens; the step-1 batch needs about 0.33-0.40M at its peak
SCALE_NLL_TOLERANCE = 0.025  # nats/token between two 128-response sets (about 3 standard errors)


def scale_checks(roomy: dict, tight: dict) -> dict:
    """Does a rollout that had to park sequences on the host sample like one that did not?"""
    stats = tight["admission"]
    gap = tight["nll"]["nll_per_token"] - roomy["nll"]["nll_per_token"]
    checks = {
        "roomy_never_parked": roomy["admission"]["offload_pages"] == 0,
        "tight_parked_and_restored": stats["offload_pages"] > 0 and stats["restore_pages"] == stats["offload_pages"]
                                     and stats["spec_restores"] > 0,
        "nll_gap": gap, "nll_tolerance": SCALE_NLL_TOLERANCE, "nll_ok": abs(gap) < SCALE_NLL_TOLERANCE,
        "acceptance_gap": abs(tight["acceptance"] - roomy["acceptance"]),
        "worst_sequence_nll": {"roomy": max(roomy["nll"]["per_sequence"]), "tight": max(tight["nll"]["per_sequence"])},
        "reward": {"roomy": roomy["reward_mean"], "tight": tight["reward_mean"]},
        "len_mean": {"roomy": roomy["tokens"] / roomy["n"], "tight": tight["tokens"] / tight["n"]}}
    checks["acceptance_ok"] = checks["acceptance_gap"] < 0.02
    checks["pass"] = bool(checks["roomy_never_parked"] and checks["tight_parked_and_restored"]
                          and checks["nll_ok"] and checks["acceptance_ok"])
    return checks


def run_scale_pressure(out_dir: str, git_sha: str, image_id: str, commit) -> dict:
    """The first training batch (16 x 8, 16K cap) twice: default pool, and a pool too small for it.

    Every RQ4/RQ2 set and the batch-256 sweep cells need more KV than the GPU pool, so they
    run with sequences parked on the host. This is that path at the training batch size,
    judged by the engine's own eager full-attention score of every response.
    """
    import torch

    from ssgrpo.bench.jobs import prompts_sha, write_jsonl_gz
    from ssgrpo.engine.sparsespec_engine import SparseSpecEngine
    from ssgrpo.results import checkpoint
    from ssgrpo.reward import score_batch

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    report = {"status": "running", "kind": "parking-at-scale", "git_sha": git_sha, "base_image": image_id,
              "checkpoint": checkpoint(0), "started": time.time(), "gpu": torch.cuda.get_device_name(0),
              "pools": SCALE_POOLS, "n": C.SAMPLES_PER_PROMPT, "max_tokens": C.MAX_RESPONSE_TOKENS,
              "temperature": C.ROLLOUT_TEMPERATURE, "seed": 0, "sets": {},
              "interpretation": "Corruption check at the training batch size; not an RQ1 or RQ4 result."}

    def save():
        (out / "meta.json").write_text(json.dumps(report, indent=2))
        commit()

    save()
    try:
        inputs = Path("/root/reference-inputs")
        items = json.loads((inputs / "prompts.json").read_text())
        prompts = [item["prompt_ids"] for item in items]
        if len(prompts) != C.PROMPTS_PER_STEP or prompts_sha(prompts) != json.loads((inputs / "meta.json").read_text())["prompts_sha"]:
            raise RuntimeError("Saved first-batch prompt identity changed")
        report["prompts_sha"] = prompts_sha(prompts)
        n = C.SAMPLES_PER_PROMPT
        for name, capacity in SCALE_POOLS.items():
            print(f"[scale] {name}: pool {capacity}", flush=True)
            engine = SparseSpecEngine(**checkpoint(0), seed=0, max_num_seqs=C.ROLLOUTS_PER_STEP, kv_capacity=capacity)
            result = engine.generate(prompts, n, C.ROLLOUT_TEMPERATURE, C.MAX_RESPONSE_TOKENS)
            cell = check_rollouts(result.rollouts, len(prompts) * n, C.MAX_RESPONSE_TOKENS, engine.eos_ids)
            cell.update(rollout_s=result.t_end - result.t_start, iterations=len(result.step_logs),
                        admission=result.meta["admission"], graph_tokens=result.meta["graph_tokens"],
                        engine=result.meta,
                        acceptance=sum(log.tokens_accepted or 0 for log in result.step_logs)
                        / sum(log.tokens_drafted or 0 for log in result.step_logs))
            report["sets"][name] = cell
            save()
            print(f"[scale] {name}: {cell['rollout_s']:.0f}s, scoring {cell['tokens']} tokens", flush=True)
            scored = []
            for k, rollout in enumerate(result.rollouts):
                prompt = prompts[k // n]
                logprobs = engine.prompt_logprobs(prompt + rollout.token_ids)[len(prompt) - 1:]
                if len(logprobs) != len(rollout.token_ids):
                    raise RuntimeError("Scored length differs from the response")
                scored.append((-sum(logprobs), len(logprobs)))
            cell["nll"] = nll_summary(scored)
            texts = [engine.tokenizer.decode(r.token_ids, skip_special_tokens=False) for r in result.rollouts]
            rewards = score_batch([(text, items[k // n]["answer"], r.finish_reason)
                                   for k, (text, r) in enumerate(zip(texts, result.rollouts))], workers=4)
            cell["reward_mean"] = sum(rewards) / len(rewards)
            write_jsonl_gz(out / "samples" / f"{name}.jsonl.gz", [
                {"id": items[k // n]["id"], "sample_idx": k % n, "n_tokens": len(r.token_ids),
                 "finish_reason": r.finish_reason, "reward": rewards[k],
                 "self_nll_per_token": scored[k][0] / scored[k][1]} for k, r in enumerate(result.rollouts)])
            save()
            engine = result = None
            gc.collect()
            torch.cuda.empty_cache()
        report["checks"] = scale_checks(report["sets"]["roomy"], report["sets"]["tight"])
        save()
        if not report["checks"]["pass"]:
            raise RuntimeError(f"Parking at scale failed: {report['checks']}")
        report["status"] = "passed"
        return report
    except Exception:
        report["status"], report["error"] = "failed", traceback.format_exc()
        raise
    finally:
        report["finished"] = time.time()
        save()


# ---------------------------------------------------------------- does temperature reach sampling?
CHECK_TEMPERATURES = (1.0, 0.65, 0.3)


def temperature_checks(cells: dict) -> dict:
    """cells: temperature -> {"nll": summary scored at T=1, "acceptance": float, "common_prefix": float}.

    Sampling at a lower temperature picks more probable tokens, so the same samples
    scored by the untempered model must have a lower NLL, and a prompt's samples must
    agree for longer. Acceptance is reported, not judged: how it should move is the
    empirical question.
    """
    order = sorted(cells, reverse=True)
    nll = [cells[t]["nll"]["nll_per_token"] for t in order]
    prefix = [cells[t]["common_prefix"] for t in order]
    return {"temperatures": order, "nll_at_T1_scoring": nll, "common_prefix": prefix,
            "acceptance": [cells[t]["acceptance"] for t in order],
            "nll_decreases": all(b < 0.9 * a for a, b in zip(nll, nll[1:])),
            "prefix_increases": all(b > a for a, b in zip(prefix, prefix[1:])),
            "pass": all(b < 0.9 * a for a, b in zip(nll, nll[1:])) and all(b > a for a, b in zip(prefix, prefix[1:]))}


def mean_common_prefix(responses: list[list[int]], n: int) -> float:
    """Mean length of the shared opening over all pairs of a prompt's n samples."""
    lengths = []
    for start in range(0, len(responses), n):
        group = responses[start:start + n]
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                k = 0
                for a, b in zip(group[i], group[j]):
                    if a != b:
                        break
                    k += 1
                lengths.append(k)
    if not lengths:
        raise ValueError("Need at least two samples per prompt")
    return sum(lengths) / len(lengths)


def run_temperature_check(out_dir: str, git_sha: str, image_id: str, commit) -> dict:
    """Same prompts at T = 1.0, 0.65 and 0.3 on one engine; score every response at T = 1."""
    import torch

    from ssgrpo.bench.jobs import prompts_sha
    from ssgrpo.data import build_prompt_ids, load_rq4_heldout
    from ssgrpo.engine.sparsespec_engine import SparseSpecEngine
    from ssgrpo.results import checkpoint

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    n_prompts, n = 8, N_SAMPLES
    report = {"status": "running", "kind": "temperature-check", "git_sha": git_sha, "base_image": image_id,
              "checkpoint": checkpoint(0), "started": time.time(), "gpu": torch.cuda.get_device_name(0),
              "engine_kwargs": {**COMMON, **CONFIGS["fast"], "max_num_seqs": 32}, "n_prompts": n_prompts, "n": n,
              "max_tokens": MAX_TOKENS, "temperatures": CHECK_TEMPERATURES, "cells": {}}

    def save():
        (out / "meta.json").write_text(json.dumps(report, indent=2))
        commit()

    save()
    try:
        engine = SparseSpecEngine(**checkpoint(0), seed=0, **report["engine_kwargs"])
        prompts = [build_prompt_ids(engine.tokenizer, item["problem"]) for item in load_rq4_heldout()[:n_prompts]]
        report["prompts_sha"] = prompts_sha(prompts)
        cells = {}
        for temperature in CHECK_TEMPERATURES:
            result = engine.generate(prompts, n, temperature, MAX_TOKENS)
            cell = check_rollouts(result.rollouts, n_prompts * n, MAX_TOKENS, engine.eos_ids)
            responses = [r.token_ids for r in result.rollouts]
            scored = []
            for k, ids in enumerate(responses):
                prompt = prompts[k // n]
                logprobs = engine.prompt_logprobs(prompt + ids)[len(prompt) - 1:]  # untempered model
                scored.append((-sum(logprobs), len(logprobs)))
            drafted = sum(log.tokens_drafted or 0 for log in result.step_logs)
            cell.update(nll=nll_summary(scored), common_prefix=mean_common_prefix(responses, n),
                        acceptance=sum(log.tokens_accepted or 0 for log in result.step_logs) / drafted,
                        drafted=drafted, graph_tokens=result.meta["graph_tokens"])
            cells[temperature] = cell
            report["cells"][str(temperature)] = cell
            save()
            print(f"[temperature] T={temperature}: nll {cell['nll']['nll_per_token']:.4f} "
                  f"acceptance {cell['acceptance']:.4f} prefix {cell['common_prefix']:.1f}", flush=True)
        report["checks"] = temperature_checks(cells)
        save()
        if not report["checks"]["pass"]:
            raise RuntimeError(f"Temperature does not reach sampling as expected: {report['checks']}")
        report["status"] = "passed"
        return report
    except Exception:
        report["status"], report["error"] = "failed", traceback.format_exc()
        raise
    finally:
        report["finished"] = time.time()
        save()
