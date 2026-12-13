"""EAGLE-3 on vLLM next to SparseSpec and plain vLLM.

A separately trained drafter (AngelSlim/Qwen3-1.7B_eagle3, 2 greedy draft tokens, vLLM's
standard rejection sampler) on the checkpoints and batches the other arms used. Reads:

  results/rq2-vllm-eagle3-seed0/   200 held-out prompts x 2 samples at checkpoints 0/50/100
  results/rq1-vllm-eagle3/         training batches 1/26/51/76
  results/rq1-sweep-vllm-eagle3/   batch 32/64/128/256 at the 16K cap
  results/rq1-vllm-control-b/      plain vLLM, batch 1, on B's account (calibrates account and day)
  results/rq4-vllm-eagle3-seed2/   200 held-out prompts x 8 samples at checkpoint 0 (if present)

Speed ratios use C's definitions (analysis/rq1_training.py, analysis/rq1_sweep.py): tokens/s
against in-loop vLLM for the training batches, against results/rq1-sweep-vllm for the sweep.
Acceptance is accepted / drafted tokens from vLLM's scheduler stats. It is not comparable in
level with SparseSpec's: EAGLE-3 verifies 2 greedy drafts per step, SparseSpec 8 sampled ones.
Tokens per verification (1 + accepted drafts) is the comparable yield.

The sample check reuses C's RQ4 test and margins against results/rq4-vllm-seed0. It was not
pre-registered, and vLLM has 8 samples per prompt where EAGLE-3 has 2. A token-weighted NLL per
prompt is biased when the two sides have different sample counts (about -0.0008 nats/token
between vLLM's own 2-sample and 6-sample halves), so NLL is also reported matched: EAGLE-3's two
samples against the mean over all 28 pairs of vLLM's eight.

The 8-sample set at checkpoint 0 tests whether that shift is real. Its test was fixed on the
team board before the run (2026-12-12): C's RQ4 comparison unchanged, against vLLM seed 0
(primary) and seed 1, with NLL per token as the primary measure.

    PYTHONPATH=. python analysis/rq2_eagle3.py
Writes analysis/out/rq2_eagle3.json.
"""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

from analysis import rq1_sweep, rq1_training, rq4_equivalence
from analysis.rq2_acceptance import acceptance_by_phase, acceptance_by_position, phase_total
from ssgrpo import results as R
from ssgrpo import stats as S
from ssgrpo.bench.jobs import read_jsonl_gz
from ssgrpo.engine.interface import EngineStepLog

ROOT = Path(__file__).resolve().parent.parent
ACCEPTANCE_RUN, TRAIN_RUN, SWEEP_RUN, CONTROL_RUN = "rq2-vllm-eagle3-seed0", "rq1-vllm-eagle3", "rq1-sweep-vllm-eagle3", "rq1-vllm-control-b"
CHECK_RUN, CHECK_REFERENCES = "rq4-vllm-eagle3-seed2", ("rq4-vllm-seed0", "rq4-vllm-seed1")
STEPS = rq1_training.STEPS
RATIO_KEYS = ("time", "tok_s", "full_tok_s", "tail_tok_s")


def _meta(run: str) -> dict:
    return json.loads((R.run_dir(run) / "meta.json").read_text())


def _logs(run: str, label: str) -> list[dict]:
    return R.read_jsonl(R.run_dir(run) / "engine_logs" / f"{label}.jsonl.gz")


def _checked(entry: dict, reference: dict, what: str) -> dict:
    """A finished label that saw the same prompts from the same checkpoint as the run it is compared with."""
    if entry.get("status") != "done":
        raise ValueError(f"Label not finished: {what}")
    if entry["prompts_sha"] != reference["prompts_sha"] or entry["checkpoint"] != reference["checkpoint"]:
        raise ValueError(f"Prompts or checkpoint differ from the reference run: {what}")
    return entry


def _same_samples(run_a: str, run_b: str, label: str) -> bool:
    """Every (prompt, sample) has the same length, finish reason, reward and engine log-probability sum."""
    key = lambda x: (x["id"], x["sample_idx"], x["n_tokens"], x["finish_reason"], x["reward"], x.get("engine_logprob_sum"))  # noqa: E731
    a, b = (sorted(key(x) for x in read_jsonl_gz(R.run_dir(r) / "samples" / f"{label}.jsonl.gz")) for r in (run_a, run_b))
    return a == b


def acceptance(run: str, label: str, entry: dict) -> dict:
    """Acceptance for one label: overall, by draft position, by phase and by position in the response."""
    raw = _logs(run, label)
    n = entry["summary"]["n_samples"]
    slots = phase_total(n, entry["engine_meta"]["max_num_seqs"])
    logs = [EngineStepLog(r["t"], min(r["active_seqs"], slots), r["tokens_emitted"], r["tokens_accepted"], r["tokens_drafted"]) for r in raw]
    tot = entry["engine_meta"]["spec_decode"]
    drafted, accepted = sum(r["tokens_drafted"] for r in raw), sum(r["tokens_accepted"] for r in raw)
    if (drafted, accepted) != (tot["tokens_drafted"], tot["tokens_accepted"]):
        raise ValueError(f"Engine logs and rollout totals disagree: {run}/{label}")
    k = entry["engine_meta"]["speculative_config"]["num_speculative_tokens"]
    if drafted != k * tot["num_drafts"]:
        raise ValueError(f"Drafted tokens are not K per verification: {run}/{label}")
    emitted = sum(r["tokens_emitted"] for r in raw)
    return {"drafted": drafted, "accepted": accepted, "acceptance": accepted / drafted,
            "verifications": tot["num_drafts"], "tokens_per_verification": 1 + accepted / tot["num_drafts"],
            "acceptance_by_draft_position": [a / tot["num_drafts"] for a in tot["accepted_per_pos"]],
            # > 0: verifications whose accepted tokens were cut at EOS or the cap, or padded first steps;
            # < 0: steps that emitted a token without drafts (vLLM resumed a preempted request).
            "drafted_minus_expected": drafted - k * (emitted - accepted - n),
            "phases": acceptance_by_phase(logs, raw[0]["t_start"], slots),
            "by_position": acceptance_by_position(raw, n, slots)}


def acceptance_sets() -> list[dict]:
    drift = R.load_drift_summary()["summary"]
    out = []
    reference = _meta("rq4-vllm-seed0")["labels"]
    for label, entry in _meta(ACCEPTANCE_RUN)["labels"].items():
        step, s = _checked(entry, reference[label], f"{ACCEPTANCE_RUN}/{label}")["spec"]["ckpt"], entry["summary"]
        if entry["checkpoint"] != R.checkpoint(step):
            raise ValueError(f"Checkpoint provenance mismatch: {label}")
        out.append({"label": label, "checkpoint": step, "policy_drift_kl_per_token": drift[str(step)]["kl_per_token"],
                    "n_samples": s["n_samples"], "mean_len": s["len/mean"], "reward": s["reward/mean"],
                    "tok_s": s["rollout/tokens_per_s"], **acceptance(ACCEPTANCE_RUN, label, entry)})
    return sorted(out, key=lambda p: p["checkpoint"])


def training_batches() -> dict:
    """C's per-step table with an EAGLE-3 column, ratios against in-loop vLLM as in rq1_training."""
    data = rq1_training.load()
    ref, arms = data["vLLM in-loop"], {"SparseSpec": data["SparseSpec"], "EAGLE-3": {}}
    reference = _meta("rq1-sparsespec")["labels"]
    for label, entry in _meta(TRAIN_RUN)["labels"].items():
        step, s = _checked(entry, reference[label], f"{TRAIN_RUN}/{label}")["spec"]["log_step"], entry["summary"]
        row = rq1_training._row(s["time/rollout_s"], s["time/rollout_full_batch_s"], s["time/rollout_tail_s"], s["tokens_total"],
                                s["rollout/full_batch_tokens_per_s"], s["rollout/tail_tokens_per_s"], s["len/mean"], s["reward/mean"])
        b = ref[step]
        row["vs_inloop"] = {"time": b["wall_s"] / row["wall_s"], "tok_s": row["tok_s"] / b["tok_s"],
                            "full_tok_s": row["full_tok_s"] / b["full_tok_s"], "tail_tok_s": row["tail_tok_s"] / b["tail_tok_s"]}
        row["gpu_peak_gb"] = s.get("mem/gpu_peak_gb")
        row["acceptance"] = acceptance(TRAIN_RUN, label, entry)
        arms["EAGLE-3"][step] = row
    summary = {arm: {k: sum(rows[s]["vs_inloop"][k] for s in STEPS) / len(STEPS) for k in RATIO_KEYS} for arm, rows in arms.items()}
    summary["EAGLE-3 vs SparseSpec"] = {k: sum(arms["EAGLE-3"][s]["vs_inloop"][k] / arms["SparseSpec"][s]["vs_inloop"][k] for s in STEPS) / len(STEPS)
                                        for k in RATIO_KEYS}
    control = _checked(_meta(CONTROL_RUN)["labels"]["train-step1"], _meta("rq1-vllm")["labels"]["train-step1"], CONTROL_RUN)["summary"]
    theirs = data["vLLM harness"][1]
    # Same account, day and harness as the EAGLE-3 runs: the cleanest single ratio (batch 1 only).
    for arm in arms.values():
        arm[1]["tok_s_vs_control"] = arm[1]["tok_s"] / control["rollout/tokens_per_s"]
    return {"per_step": {arm: {str(s): rows[s] for s in STEPS} for arm, rows in {"vLLM in-loop": ref, **arms}.items()},
            "mean_vs_inloop": summary,
            "control": {"tokens": control["tokens_total"], "tokens_in_rq1_vllm": theirs["tokens"],
                        "same_samples": _same_samples(CONTROL_RUN, "rq1-vllm", "train-step1"),
                        "wall_s": control["time/rollout_s"], "wall_s_in_rq1_vllm": theirs["wall_s"],
                        "tok_s_ratio_to_rq1_vllm": control["rollout/tokens_per_s"] / theirs["tok_s"]},
            # Batch 1 and the sweep's 128-sequence cell are the same job on two engines: a free repeat.
            "repeat": repeat()}


def repeat() -> dict:
    a, b = _meta(TRAIN_RUN)["labels"]["train-step1"], _meta(SWEEP_RUN)["labels"]["bs128-cap16k"]
    key = lambda x: (x["id"], x["sample_idx"], x["n_tokens"], x["finish_reason"], x["reward"], x.get("engine_logprob_sum"))  # noqa: E731
    sa = sorted(key(x) for x in read_jsonl_gz(R.run_dir(TRAIN_RUN) / "samples" / "train-step1.jsonl.gz"))
    sb = sorted(key(x) for x in read_jsonl_gz(R.run_dir(SWEEP_RUN) / "samples" / "bs128-cap16k.jsonl.gz"))
    return {"same_prompts": a["prompts_sha"] == b["prompts_sha"], "same_samples": sa == sb,
            "wall_s": [a["summary"]["time/rollout_s"], b["summary"]["time/rollout_s"]],
            "tok_s": [a["summary"]["rollout/tokens_per_s"], b["summary"]["rollout/tokens_per_s"]]}


def sweep() -> dict:
    """The 16K-cap row: tokens/s against results/rq1-sweep-vllm for SparseSpec (C's numbers) and EAGLE-3."""
    data = rq1_sweep.load()
    out, reference = {}, _meta("rq1-sweep-vllm")["labels"]
    for label, entry in _meta(SWEEP_RUN)["labels"].items():
        s, b, ss = _checked(entry, reference[label], f"{SWEEP_RUN}/{label}")["summary"], data["vLLM"][label], data["SparseSpec"][label]
        tails = min(b["tail_s"], s["time/rollout_tail_s"]) >= rq1_sweep.MIN_TAIL_S
        out[label] = {"bs": b["bs"], "vllm_tok_s": b["tok_s"], "sparsespec_tok_s": ss["tok_s"], "eagle3_tok_s": s["rollout/tokens_per_s"],
                      "sparsespec_tokps_ratio": ss["tokps_ratio"], "eagle3_tokps_ratio": s["rollout/tokens_per_s"] / b["tok_s"],
                      "eagle3_full_tokps_ratio": s["rollout/full_batch_tokens_per_s"] / b["full_tok_s"],
                      "eagle3_tail_tokps_ratio": s["rollout/tail_tokens_per_s"] / b["tail_tok_s"] if tails else None,
                      "eagle3_speedup_wall": b["wall_s"] / s["time/rollout_s"], "eagle3_mean_len": s["len/mean"], "vllm_mean_len": b["mean_len"],
                      "eagle3_gpu_peak_gb": s.get("mem/gpu_peak_gb"), "vllm_gpu_peak_gb": b["gpu_peak_gb"],
                      "acceptance": acceptance(SWEEP_RUN, label, entry)}
    return dict(sorted(out.items(), key=lambda kv: kv[1]["bs"]))


def matched_nll(a: dict, b: dict) -> dict:
    """NLL per token, b minus a, with the same number of samples per prompt on both sides: b's
    samples against the mean over every same-sized subset of a's (28 pairs of 8 for 2 samples)."""
    def by_prompt(scores):
        out = {}
        for r in scores:
            out.setdefault(r["id"], []).append((r["logprob_sum"], r["n_tokens"]))
        return out

    nll = lambda rows: -sum(lp for lp, _ in rows) / sum(n for _, n in rows)  # noqa: E731
    pa, pb = by_prompt(a["scores"]), by_prompt(b["scores"])
    if set(pa) != set(pb):
        raise ValueError("Prompt ids differ")
    diffs = []
    for pid, rows in pb.items():
        subsets = list(combinations(pa[pid], len(rows)))
        diffs.append(nll(rows) - sum(nll(sub) for sub in subsets) / len(subsets))
    r = S.tost_paired(diffs, rq4_equivalence.MARGINS["nll_per_token"]).to_dict()
    return {**r, "interval_excludes_zero": r["ci"][0] > 0 or r["ci"][1] < 0}


def sample_check() -> dict:
    """C's RQ4 comparison (paired by prompt, TOST at C's margins) of the EAGLE-3 samples against vLLM
    seed 0, plus the matched NLL. "equivalent" means the 90% interval is inside the margin; a
    difference can be inside the margin and still not zero, so that is flagged separately."""
    root, out = ROOT / "results", {}
    for label in _meta(ACCEPTANCE_RUN)["labels"]:
        a = rq4_equivalence.load(root, f"rq4-vllm-seed0/{label}", None)
        b = rq4_equivalence.load(root, f"{ACCEPTANCE_RUN}/{label}", None)
        res = rq4_equivalence.compare(a, b)
        for r in res.values():
            r["interval_excludes_zero"] = r["ci"][0] > 0 or r["ci"][1] < 0
        res["nll_per_token_matched"] = matched_nll(a, b)
        out[label] = res
    return out


def sample_check_8() -> dict | None:
    """The planned check: EAGLE-3 (seed 2) minus each vLLM reference at checkpoint 0, C's RQ4 test
    unchanged. Both sides have 8 samples per prompt and max_num_seqs=256, so no matching is needed."""
    if not (R.run_dir(CHECK_RUN) / "meta.json").exists():
        return None
    root, label = ROOT / "results", "step000"
    entry = _meta(CHECK_RUN)["labels"][label]
    b = rq4_equivalence.load(root, f"{CHECK_RUN}/{label}", None)
    if b["scores"] is None:  # compare() would silently leave out NLL, the primary measure
        raise ValueError(f"{CHECK_RUN} has not been scored")
    out = {"acceptance": acceptance(CHECK_RUN, label, entry), "tok_s": entry["summary"]["rollout/tokens_per_s"], "against": {}}
    for ref in CHECK_REFERENCES:
        reference = _meta(ref)["labels"][label]
        spec, ref_spec = _checked(entry, reference, f"{CHECK_RUN} against {ref}")["spec"], reference["spec"]
        same = all(spec[k] == ref_spec[k] for k in ("n", "max_tokens", "temperature")) and \
            spec["engine_kwargs"]["max_num_seqs"] == ref_spec["engine_kwargs"]["max_num_seqs"]
        if not same or spec["seed"] == ref_spec["seed"]:
            raise ValueError(f"{CHECK_RUN} must match {ref} in samples per prompt, cap, temperature and concurrency, with a different seed")
        a = rq4_equivalence.load(root, f"{ref}/{label}", None)
        if a["scores"] is None:
            raise ValueError(f"{ref} has not been scored")
        res = rq4_equivalence.compare(a, b)
        # Secondary: the same measure from each engine's own log-probabilities, without the common scorer.
        own = lambda x: {k: -v for k, v in S.per_prompt(x["samples"], "engine_logprob_sum", "n_tokens").items()}  # noqa: E731
        res["nll_per_token_engine"] = S.tost_paired(S.paired_diffs(own(b), own(a)), rq4_equivalence.MARGINS["nll_per_token"]).to_dict()
        for r in res.values():
            r["interval_excludes_zero"] = r["ci"][0] > 0 or r["ci"][1] < 0
            r["ci95"] = _ci95(r)
        out["against"][ref] = res
    # Not in the plan, so exploratory: the same test against SparseSpec's RQ4 set at this checkpoint
    # (8 samples per prompt on both sides; the SparseSpec set ran 128 sequences at once).
    ss = rq4_equivalence.load(root, f"rq4-sparsespec-seed0/{label}", None)
    r = rq4_equivalence.compare(ss, b)["nll_per_token"]
    out["exploratory"] = {"eagle3_minus_sparsespec_nll_per_token": {**r, "interval_excludes_zero": r["ci"][0] > 0 or r["ci"][1] < 0, "ci95": _ci95(r)},
                          "primary_robustness": _robustness(rq4_equivalence.load(root, f"{CHECK_REFERENCES[0]}/{label}", None), b)}
    return out


def _robustness(a: dict, b: dict) -> dict:
    """How much the primary NLL result (b minus a) depends on the planned definition. Not in the plan."""
    from scipy import stats

    margin = rq4_equivalence.MARGINS["nll_per_token"]

    def per_prompt(x: dict, weighted: bool, keep_truncated: bool) -> dict:
        reason = {(r["id"], r["sample_idx"]): r["finish_reason"] for r in x["samples"]}
        rows: dict = {}
        for r in x["scores"]:
            if keep_truncated or reason[(r["id"], r["sample_idx"])] != "length":
                rows.setdefault(r["id"], []).append((r["logprob_sum"], r["n_tokens"]))
        if weighted:
            return {k: -sum(lp for lp, _ in v) / sum(n for _, n in v) for k, v in rows.items()}
        return {k: sum(-lp / n for lp, n in v) / len(v) for k, v in rows.items()}

    def test(diffs: list[float]) -> dict:
        r = S.tost_paired(diffs, margin).to_dict()
        return {"mean": r["mean"], "ci": r["ci"], "n": r["n"], "interval_excludes_zero": r["ci"][0] > 0 or r["ci"][1] < 0}

    def diffs(weighted: bool = True, keep_truncated: bool = True) -> list[float]:
        pa, pb = per_prompt(a, weighted, keep_truncated), per_prompt(b, weighted, keep_truncated)
        return [pb[k] - pa[k] for k in pb if k in pa]

    d = diffs()
    mean = sum(d) / len(d)
    worst = max(range(len(d)), key=lambda i: abs(d[i] - mean))
    flips = sum(not test(d[:i] + d[i + 1:])["interval_excludes_zero"] for i in range(len(d)))
    negative = sum(x < 0 for x in d)
    return {"planned": test(d), "prompts_with_negative_difference": negative,
            "sign_test_p": float(stats.binomtest(negative, len(d), 0.5).pvalue),
            "without_most_influential_prompt": test(d[:worst] + d[worst + 1:]),
            "single_prompt_removals_that_include_zero": flips,
            "unweighted_mean_over_samples": test(diffs(weighted=False)),
            "without_truncated_samples": test(diffs(keep_truncated=False))}


def _ci95(r: dict) -> list[float]:
    """95% interval of a paired mean difference from its mean, standard error and n."""
    from scipy import stats

    half = float(stats.t.ppf(0.975, r["n"] - 1)) * r["se"]
    return [r["mean"] - half, r["mean"] + half]


def main():
    res = {"acceptance_sets": acceptance_sets(), "training_batches": training_batches(), "sweep_16k": sweep(), "sample_check": sample_check(),
           "sample_check_8": sample_check_8()}
    out = ROOT / "analysis" / "out" / "rq2_eagle3.json"
    out.write_text(json.dumps(res, indent=2))
    print("Acceptance by checkpoint (200 prompts x 2):")
    for p in res["acceptance_sets"]:
        pos = "  ".join(f"{b['from']}-{b['to']}: {b['acceptance']:.3f}" for b in p["by_position"])
        print(f"  step {p['checkpoint']:3d}  {p['acceptance']:.4f}  by draft position {[round(x, 3) for x in p['acceptance_by_draft_position']]}  "
              f"{p['tokens_per_verification']:.3f} tokens/verification\n      {pos}")
    tb = res["training_batches"]
    print("Training batches, tokens/s (ratio to in-loop vLLM):")
    for s in STEPS:
        r = {a: tb["per_step"][a][str(s)] for a in tb["per_step"]}
        print(f"  step {s:2d}  vLLM {r['vLLM in-loop']['tok_s']:5.0f}  SparseSpec {r['SparseSpec']['tok_s']:5.0f} (x{r['SparseSpec']['vs_inloop']['tok_s']:.2f})  "
              f"EAGLE-3 {r['EAGLE-3']['tok_s']:5.0f} (x{r['EAGLE-3']['vs_inloop']['tok_s']:.2f}; full x{r['EAGLE-3']['vs_inloop']['full_tok_s']:.2f}, "
              f"tail x{r['EAGLE-3']['vs_inloop']['tail_tok_s']:.2f}; acceptance {r['EAGLE-3']['acceptance']['acceptance']:.3f})")
    print("  mean of four:", json.dumps({a: {k: round(v, 3) for k, v in d.items()} for a, d in tb["mean_vs_inloop"].items()}))
    print("  batch 1 against the same-account control:", {a: round(tb["per_step"][a]["1"]["tok_s_vs_control"], 3) for a in ("SparseSpec", "EAGLE-3")})
    print("  control:", json.dumps(tb["control"]))
    print("  repeat:", json.dumps(tb["repeat"]))
    print("Sweep, 16K cap, tokens/s ratio to vLLM:")
    for label, c in res["sweep_16k"].items():
        print(f"  {label:13} SparseSpec x{c['sparsespec_tokps_ratio']:.2f}  EAGLE-3 x{c['eagle3_tokps_ratio']:.2f} (full x{c['eagle3_full_tokps_ratio']:.2f}, "
              f"tail {'x%.2f' % c['eagle3_tail_tokps_ratio'] if c['eagle3_tail_tokps_ratio'] else '-'})  acceptance {c['acceptance']['acceptance']:.3f}  "
              f"drafted-expected {c['acceptance']['drafted_minus_expected']}")
    print("Sample check against rq4-vllm-seed0 (EAGLE-3 - vLLM, paired by prompt, 90% CI):")
    for label, r in res["sample_check"].items():
        print("  " + label + "  " + "  ".join(f"{k} {v['mean']:+.4f} [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}] "
                                               f"{'in margin' if v['equivalent'] else 'inconclusive'}{', excludes 0' if v['interval_excludes_zero'] else ''}" for k, v in r.items()))
    if res["sample_check_8"]:
        print(f"Planned 8-sample check at checkpoint 0 (EAGLE-3 seed 2 - vLLM; acceptance {res['sample_check_8']['acceptance']['acceptance']:.4f}):")
        for ref, r in res["sample_check_8"]["against"].items():
            print("  " + ref + "  " + "  ".join(f"{k} {v['mean']:+.4f} [{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}] "
                                                 f"{'in margin' if v['equivalent'] else 'inconclusive'}{', excludes 0' if v['interval_excludes_zero'] else ''}" for k, v in r.items()))


if __name__ == "__main__":
    main()
