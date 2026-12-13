"""RQ2 acceptance versus baseline policy drift.

Reads completed SparseSpec harness labels (including the RQ4 T=1 runs), the RQ1 training
batches (results/rq1-sparsespec) and the 30-step SparseSpec training arm
(results/sparsespec-seed0). Writes analysis/out/rq2_acceptance.json,
analysis/out/rq2_training_batches.json and analysis/out/rq2_training_arm.json. No GPU.
The RQ2 figure (figures/poster_rq2.*) is drawn from the first two of those files by
analysis/poster_figures.py::fig_rq2.

    PYTHONPATH=. python analysis/rq2_acceptance.py rq4-sparsespec-seed0 rq2-sparsespec-t065-seed0

Point estimates are proposal-weighted. Scheduler rounds are correlated, so this
script does not invent binomial confidence intervals from token counts.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path

from ssgrpo import config as C, results as R
from ssgrpo.engine.interface import EngineStepLog, phase_split

ROOT = Path(__file__).resolve().parent.parent
SETTING_KEYS = ("engine", "kv_cache", "draft_length", "kv_capacity", "budget_ratio",
                "num_min_budget", "max_num_seqs", "chunk_size", "max_model_len",
                "cuda_graphs", "async_cpu", "prefix_caching", "reserve", "admission_policy")
BLOCKS = 20


def acceptance_by_phase(logs: list[EngineStepLog], t_start: float, total_seqs: int) -> dict:
    if not logs or type(total_seqs) is not int or total_seqs < 1 or not math.isfinite(t_start):
        raise ValueError("Need nonempty logs and a positive sequence count")
    previous = t_start
    for row in logs:
        a, d = row.tokens_accepted, row.tokens_drafted
        if type(a) is not int or type(d) is not int or not 0 <= a <= d:
            raise ValueError("Missing or invalid SparseSpec acceptance counts")
        if not math.isfinite(row.t) or row.t < previous or type(row.active_seqs) is not int or not 1 <= row.active_seqs <= total_seqs:
            raise ValueError("Invalid log timestamp or unfinished sequence count")
        previous = row.t
    accepted = phase_split([replace(r, tokens_emitted=r.tokens_accepted) for r in logs], t_start, total_seqs, C.TAIL_ACTIVE_FRACTION)
    drafted = phase_split([replace(r, tokens_emitted=r.tokens_drafted) for r in logs], t_start, total_seqs, C.TAIL_ACTIVE_FRACTION)
    timing = phase_split(logs, t_start, total_seqs, C.TAIL_ACTIVE_FRACTION)
    out = {}
    for phase in ("full", "tail", "all"):
        keys = ("full", "tail") if phase == "all" else (phase,)
        a = sum(accepted[f"{k}_tokens"] for k in keys)
        d = sum(drafted[f"{k}_tokens"] for k in keys)
        out[phase] = {"accepted": a, "drafted": d, "acceptance": a / d if d else None,
                      "seconds": sum(timing[f"{k}_s"] for k in keys)}
    return out


def block_acceptance(logs: list[EngineStepLog], blocks: int = BLOCKS) -> dict:
    """Run-to-run noise is not available from one run, so show within-run spread instead:
    acceptance in consecutive blocks of scheduler iterations, and the standard error of
    their mean. Blocks are correlated (the same long requests span several), so this
    understates the true uncertainty; it is a scale, not a confidence interval."""
    if blocks < 2 or len(logs) < blocks:
        raise ValueError("Too few scheduler iterations for the requested number of blocks")
    size, values = len(logs) / blocks, []
    for b in range(blocks):
        part = logs[round(b * size):round((b + 1) * size)]
        drafted = sum(row.tokens_drafted for row in part)
        if drafted:
            values.append(sum(row.tokens_accepted for row in part) / drafted)
    if len(values) < 2:
        raise ValueError("Too few blocks with draft proposals")
    mean = sum(values) / len(values)
    variance = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
    return {"blocks": len(values), "min": min(values), "max": max(values), "mean": mean,
            "se": math.sqrt(variance / len(values))}


POSITION_EDGES = (0, 80, 180, 400, 800, 1600, 3200, 6400, 16384)
CONTAMINATION = 0.10  # stop the position curve once this share of the slots has turned over


def acceptance_by_position(rows: list[dict], n_samples: int, slots: int) -> list[dict]:
    """Acceptance against how far into its response a sequence is.

    The logs are per scheduler iteration, not per sequence. A rollout's first
    ``slots`` sequences start together, so until they begin to finish, the mean
    number of tokens emitted per running sequence is each one's position. In a
    128-sequence batch nothing replaces a finished sequence, so the survivors'
    position stays well defined to the end. In a 1,600-sequence set finished
    sequences are replaced by new ones at position 0, so the curve stops once 10%
    of the slots have turned over.
    """
    if slots < 1 or n_samples < slots:
        raise ValueError("Need at least as many samples as slots")
    rolling = n_samples > slots
    position, bins = 0.0, [[0, 0] for _ in POSITION_EDGES[:-1]]
    for row in rows:
        unfinished = row["active_seqs"]
        if rolling and n_samples - unfinished > CONTAMINATION * slots:
            break
        running = min(unfinished, slots)
        position += row["tokens_emitted"] / running
        for b, upper in enumerate(POSITION_EDGES[1:]):
            if position < upper:
                bins[b][0] += row["tokens_accepted"]
                bins[b][1] += row["tokens_drafted"]
                break
    return [{"from": lo, "to": hi, "accepted": a, "drafted": d, "acceptance": a / d}
            for (lo, hi), (a, d) in zip(zip(POSITION_EDGES, POSITION_EDGES[1:]), bins) if d >= 5000]


def phase_total(n_samples: int, max_num_seqs: int) -> int:
    """Phases describe the engine's batch: 'tail' means it is running under a quarter full.
    With more requests than slots (RQ4 sets: 1,600 requests, 128 slots) the unfinished count
    only says so once it drops below the slot count, so it is clamped to that."""
    if n_samples < 1 or max_num_seqs < 1:
        raise ValueError("Need positive sample and slot counts")
    return min(n_samples, max_num_seqs)


def load_runs(names: list[str]) -> list[dict]:
    drift = R.load_drift_summary()["summary"]
    points, inputs, configurations = [], set(), set()
    seen = set()
    for name in names:
        folder = R.run_dir(name)
        meta = json.loads((folder / "meta.json").read_text())
        if meta.get("factory") != "ssgrpo.engine.sparsespec_engine:SparseSpecEngine":
            raise ValueError(f"Not a SparseSpec harness run: {name}")
        for label, entry in meta.get("labels", {}).items():
            if entry.get("status") != "done":
                continue
            spec, summary = entry["spec"], entry["summary"]
            step = spec["ckpt"]
            if str(step) not in drift:
                raise ValueError(f"No baseline drift measurement for checkpoint {step}")
            engine = entry["engine_meta"]
            expected = R.checkpoint(step)
            if entry["checkpoint"] != expected or engine.get("model") != expected["model"] or engine.get("revision") != expected["revision"]:
                raise ValueError(f"Checkpoint provenance mismatch: {name}/{label}")
            if engine.get("seed") != spec["seed"]:
                raise ValueError(f"Engine seed differs from job spec: {name}/{label}")
            if summary["n_samples"] != summary["n_prompts"] * spec["n"]:
                raise ValueError("Sample count does not match prompt count and n")
            inputs.add((entry["prompts_sha"], spec["n"], spec["max_tokens"], spec["seed"]))
            missing = set(SETTING_KEYS) - engine.keys()
            if missing:
                raise ValueError(f"Missing effective engine settings: {sorted(missing)}")
            settings = {k: engine[k] for k in SETTING_KEYS}
            configurations.add(json.dumps({k: v for k, v in settings.items() if k != "kv_cache"}, sort_keys=True))
            key = (step, spec["temperature"], json.dumps(settings, sort_keys=True))
            if key in seen:
                raise ValueError(f"Duplicate checkpoint/temperature/settings cell: {name}/{label}")
            seen.add(key)
            raw = R.read_jsonl(folder / "engine_logs" / f"{label}.jsonl.gz")
            if not raw:
                raise ValueError(f"Empty engine logs: {name}/{label}")
            expected_log_step = spec.get("log_step") if spec.get("log_step") is not None else step
            if any(row["engine"] != engine["engine"] or row["run"] != name or row["step"] != expected_log_step or row["t_start"] != raw[0]["t_start"] for row in raw):
                raise ValueError("Engine log provenance mismatch")
            total = phase_total(summary["n_samples"], settings["max_num_seqs"])
            if any(type(row["active_seqs"]) is not int or not 1 <= row["active_seqs"] <= summary["n_samples"] for row in raw):
                raise ValueError("Invalid unfinished sequence count in engine logs")
            logs = [EngineStepLog(row["t"], min(row["active_seqs"], total), row["tokens_emitted"],
                                  row["tokens_accepted"], row["tokens_drafted"]) for row in raw]
            points.append({"run": name, "label": label, "checkpoint": step,
                "temperature": spec["temperature"], "settings": settings,
                "policy_drift_kl_per_token": drift[str(step)]["kl_per_token"],
                "phase_total": total, "iterations": len(logs),
                "phases": acceptance_by_phase(logs, raw[0]["t_start"], total),
                "blocks": block_acceptance(logs),
                "by_position": acceptance_by_position(raw, summary["n_samples"], total)})
    if not points:
        raise ValueError("No completed SparseSpec labels found")
    if len(inputs) != 1:
        raise ValueError("Compared labels must share exact prompts, sample count, length cap, and seed")
    if len(configurations) != 1:
        raise ValueError("Core RQ2 comparisons require fixed effective engine settings and version; analyze other ablations separately")
    return sorted(points, key=lambda p: (p["temperature"], p["checkpoint"], p["run"]))


def training_batches(run: str = "rq1-sparsespec") -> list[dict]:
    """The 128-sequence training batches of RQ1: one problem set per checkpoint, no turnover."""
    folder = R.run_dir(run)
    meta = json.loads((folder / "meta.json").read_text())
    out = []
    for label, entry in meta["labels"].items():
        raw = R.read_jsonl(folder / "engine_logs" / f"{label}.jsonl.gz")
        n = entry["summary"]["n_samples"]
        logs = [EngineStepLog(r["t"], r["active_seqs"], r["tokens_emitted"], r["tokens_accepted"], r["tokens_drafted"]) for r in raw]
        out.append({"run": run, "label": label, "checkpoint": entry["spec"]["ckpt"],
                    "temperature": entry["spec"]["temperature"],
                    "phases": acceptance_by_phase(logs, raw[0]["t_start"], n),
                    "by_position": acceptance_by_position(raw, n, n)})
    return out


def trend(values: list[float]) -> dict:
    """Is there a trend along a sequence of per-step values? Rank correlation with the
    position, the mean of each third (with a Welch test of first against last), a linear fit
    expressed as the change over the whole sequence with its 95% CI, and the typical move from
    one step to the next. Steps use different prompts, so most of the spread between steps is
    problem-to-problem variation; the tests treat steps as independent draws."""
    from scipy import stats

    n = len(values)
    if n < 6 or not all(math.isfinite(v) for v in values) or min(values) == max(values):
        raise ValueError("Need at least 6 finite values that are not all equal")
    k = n // 3
    rho = stats.spearmanr(range(n), values)
    fit = stats.linregress(range(n), values)
    half = float(stats.t.ppf(0.975, n - 2)) * fit.stderr
    mean = lambda x: sum(x) / len(x)  # noqa: E731
    return {"n": n, "mean": mean(values), "min": min(values), "max": max(values),
            "thirds": [mean(values[:k]), mean(values[k:n - k]), mean(values[n - k:])],
            "first_vs_last_third_welch_p": float(stats.ttest_ind(values[:k], values[n - k:], equal_var=False).pvalue),
            "spearman_rho_vs_step": float(rho.statistic), "spearman_p": float(rho.pvalue),
            "linear_change_over_run": float(fit.slope) * (n - 1),
            "linear_change_ci95": [float(fit.slope - half) * (n - 1), float(fit.slope + half) * (n - 1)],
            "mean_abs_step_change": mean([abs(b - a) for a, b in zip(values, values[1:])])}


def training_arm(run: str = "sparsespec-seed0", batches: list[dict] | None = None) -> dict:
    """Acceptance at every step of the SparseSpec training arm (RQ3's run). Here the policy
    that drafts is being trained on SparseSpec's own rollouts, one new prompt batch per step.

    Besides the overall trend it reports the trend within each position bin (which removes the
    effect of batches having different lengths) and, where an RQ1 batch used the same prompts
    (``batches`` from training_batches()), both acceptances side by side."""
    from scipy import stats

    n_seqs = C.ROLLOUTS_PER_STEP
    steps = R.engine_log_steps(run)
    if steps != list(range(1, len(steps) + 1)):
        raise ValueError("Training-arm engine logs must cover steps 1..n without gaps")
    lengths = {m["step"]: m["len/mean"] for m in R.load_metrics(run)}
    per_step, accepted, drafted = [], 0, 0
    for step in steps:
        rows = R.read_jsonl(R.run_dir(run) / "engine_logs" / f"step_{step:04d}.jsonl")
        logs = [EngineStepLog(r["t"], r["active_seqs"], r["tokens_emitted"], r["tokens_accepted"], r["tokens_drafted"]) for r in rows]
        ph = acceptance_by_phase(logs, rows[0]["t_start"], n_seqs)
        accepted += ph["all"]["accepted"]
        drafted += ph["all"]["drafted"]
        per_step.append({"step": step, "mean_len": lengths[step], "acceptance": ph["all"]["acceptance"],
                         "full": ph["full"]["acceptance"], "tail": ph["tail"]["acceptance"],
                         "by_position": acceptance_by_position(rows, n_seqs, n_seqs)})
    acc = [p["acceptance"] for p in per_step]
    by_len = stats.spearmanr([p["mean_len"] for p in per_step], acc)
    position_trend = []
    for lo, hi in zip(POSITION_EDGES, POSITION_EDGES[1:]):
        pairs = [(p["step"], b["acceptance"]) for p in per_step for b in p["by_position"] if b["from"] == lo]
        if len(pairs) >= 6:
            r = stats.spearmanr([s for s, _ in pairs], [a for _, a in pairs])
            position_trend.append({"from": lo, "to": hi, "n_steps": len(pairs), "spearman_rho_vs_step": float(r.statistic),
                                   "spearman_p": float(r.pvalue)})
    same_prompts = []
    for b in batches or []:
        step = int(b["label"].replace("train-step", ""))
        if step in lengths:
            same_prompts.append({"step": step, "arm": acc[step - 1], "rq1": b["phases"]["all"]["acceptance"],
                                 "rq1_checkpoint": b["checkpoint"]})
    return {"run": run, "pooled_acceptance": accepted / drafted, "drafted": drafted, **trend(acc),
            "spearman_rho_vs_mean_len": float(by_len.statistic), "spearman_p_vs_mean_len": float(by_len.pvalue),
            "position_trend": position_trend, "same_prompts_as_rq1": same_prompts, "per_step": per_step}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+")
    args = parser.parse_args()
    points = load_runs(args.runs)
    batches = training_batches()
    path = ROOT / "analysis" / "out" / "rq2_acceptance.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(points, indent=2))
    (path.parent / "rq2_training_batches.json").write_text(json.dumps(batches, indent=2))
    arm = training_arm(batches=batches)
    (path.parent / "rq2_training_arm.json").write_text(json.dumps(arm, indent=2))
    print(f"Analyzed {len(points)} cells; {path}")
    print("| T | checkpoint | drift KL/token | overall | full batch | tail | lowest/highest of 20 blocks |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for p in points:
        ph = p["phases"]
        tail = "n/a" if ph["tail"]["acceptance"] is None else f"{ph['tail']['acceptance']:.4f}"
        print(f"| {p['temperature']:g} | {p['checkpoint']} | {p['policy_drift_kl_per_token']:.5f} | {ph['all']['acceptance']:.4f} "
              f"| {ph['full']['acceptance']:.4f} | {tail} | {p['blocks']['min']:.3f} / {p['blocks']['max']:.3f} |")
    print("\nAcceptance by tokens into the response:")
    for p in points + batches:
        name = f"T={p['temperature']:g} ckpt {p['checkpoint']:>3} {p.get('label', '')}"
        print(f"  {name:32s} " + "  ".join(f"{b['from']}-{b['to']}: {b['acceptance']:.3f}" for b in p["by_position"]))
    print(f"\nTraining arm {arm['run']}: {arm['n']} steps, pooled {arm['pooled_acceptance']:.4f}, per step "
          f"{arm['min']:.3f}-{arm['max']:.3f} (mean {arm['mean']:.4f}), thirds " + "/".join(f"{t:.4f}" for t in arm["thirds"])
          + f", rho vs step {arm['spearman_rho_vs_step']:+.2f} (p={arm['spearman_p']:.2f}), "
          f"rho vs mean length {arm['spearman_rho_vs_mean_len']:+.2f} (p={arm['spearman_p_vs_mean_len']:.2f})")
    lo, hi = arm["linear_change_ci95"]
    print(f"  first vs last third Welch p={arm['first_vs_last_third_welch_p']:.2f}; linear change over the run "
          f"{arm['linear_change_over_run']:+.4f} [{lo:+.4f}, {hi:+.4f}]; mean |step-to-step change| {arm['mean_abs_step_change']:.4f}")
    print("  trend within position bins: " + "  ".join(f"{t['from']}-{t['to']}: {t['spearman_rho_vs_step']:+.2f} (p={t['spearman_p']:.2f}, n={t['n_steps']})"
                                                      for t in arm["position_trend"]))
    print("  same prompts as RQ1: " + "  ".join(f"step {q['step']}: arm {q['arm']:.4f} vs RQ1 ckpt {q['rq1_checkpoint']} {q['rq1']:.4f}"
                                                 for q in arm["same_prompts_as_rq1"]))


if __name__ == "__main__":
    main()
