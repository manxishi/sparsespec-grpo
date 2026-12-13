"""RQ3: wall-clock speedup per GRPO step, SparseSpec vs vLLM.

Arms (both ran A's `run_grpo`, seed 0, the same prompt order and training settings, 2x H100):
  vLLM        results/baseline-vllm-seed0/  steps 1-30 of the 100-step baseline
  SparseSpec  results/sparsespec-seed0/     B's 30-step arm

Steps are paired by prompt batch: step N of both arms trains on prompts 16(N-1) .. 16N-1 of
train_order(seed=0). Samples differ at every step and the policies differ from step 2 on, so a
paired step is "same prompts, independent draws", not "same samples".

Step accounting. `time/step_s` is the sum of
  rollout   time/rollout_call_s (engine wall clock: full-batch + tail phases from the shared
            phase_split, recomputed here from the engine logs, plus call overhead)
  reward    time/reward_s
  train     time/train_fwd_bwd_s + time/optimizer_s
  sync      time/sync_s (trainer bf16 export + engine weight load)
  other     time/other_s (engine-log write, Volume commit, resume-state saves, the baseline's
            step-25 export and W&B uploads)
plus a residual of a few tens of ms (Python between the timers).

Speedup = vLLM time / SparseSpec time. Four step-level definitions, from most to least conservative:
  whole_step       time/step_s on all 30 steps
  whole_step_noio  time/step_s, leaving out steps where either arm saved resume state or exported
  core             rollout + reward + train + sync (drops "other", which is I/O, not engine work)
  engine_swap      the baseline step with only its rollout and sync replaced by SparseSpec's;
                   holds the trainer (torch version differs between arms) and I/O at the baseline's
Each is reported as the ratio of 30-step totals (the wall-clock saving) with a paired bootstrap 95%
CI over steps, and as the geometric mean of per-step ratios with a t-interval on log ratios.

    PYTHONPATH=. python analysis/rq3_speedup.py
Writes analysis/out/rq3_speedup.json and figures/rq3_{breakdown,per_step}.{pdf,png}.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

from ssgrpo import config as C
from ssgrpo import results as R
from ssgrpo.engine.interface import phase_split

ROOT = Path(__file__).resolve().parent.parent
ARMS = {"vLLM": R.BASELINE_RUN, "SparseSpec": "sparsespec-seed0"}
N_BOOT = 10_000
COMPONENTS = ("rollout_full", "rollout_tail", "rollout_overhead", "reward", "train", "sync", "other", "residual")

# Team palette (dataviz reference palette, light mode): arms keep these colors in every A figure.
ARM_COLOR = {"vLLM": "#2a78d6", "SparseSpec": "#eb6834"}
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e6e5e0"


# ---------------------------------------------------------------- pure helpers (tested)

def components(m: dict, full_s: float | None = None, tail_s: float | None = None) -> dict:
    """Split one metrics.jsonl row into additive step-time components (seconds).

    full_s/tail_s default to the row's own phase split; pass values recomputed from the engine log to
    use those instead. The components sum to time/step_s exactly (residual absorbs the rest)."""
    full = m["time/rollout_full_batch_s"] if full_s is None else full_s
    tail = m["time/rollout_tail_s"] if tail_s is None else tail_s
    out = {
        "rollout_full": full,
        "rollout_tail": tail,
        "rollout_overhead": m["time/rollout_call_s"] - full - tail,
        "reward": m["time/reward_s"],
        "train": m["time/train_fwd_bwd_s"] + m["time/optimizer_s"],
        "sync": m["time/sync_s"],
        "other": m["time/other_s"],
    }
    out["residual"] = m["time/step_s"] - sum(out.values())
    out["rollout"] = full + tail + out["rollout_overhead"]
    out["step"] = m["time/step_s"]
    out["core"] = out["rollout"] + out["reward"] + out["train"] + out["sync"]
    return out


def geo_mean_ci(ratios, conf: float = 0.95) -> dict:
    """Geometric mean of per-step ratios with a t-interval on the log scale."""
    lr = np.log(np.asarray(ratios, dtype=float))
    n = len(lr)
    m, se = lr.mean(), lr.std(ddof=1) / math.sqrt(n)
    h = stats.t.ppf(0.5 + conf / 2, n - 1) * se
    return {"est": float(math.exp(m)), "lo": float(math.exp(m - h)), "hi": float(math.exp(m + h)), "n": n}


def ratio_of_totals_ci(num, den, n_boot: int = N_BOOT, seed: int = 0, conf: float = 0.95) -> dict:
    """sum(num)/sum(den) with a paired percentile bootstrap over steps."""
    num, den = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), size=(n_boot, len(num)))
    boot = num[idx].sum(1) / den[idx].sum(1)
    a = (1 - conf) / 2
    return {"est": float(num.sum() / den.sum()), "lo": float(np.quantile(boot, a)), "hi": float(np.quantile(boot, 1 - a)),
            "n": len(num)}


def paired_diff_ci(a, b, conf: float = 0.95) -> dict:
    """Mean of a - b with a t-interval."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    n = len(d)
    se = d.std(ddof=1) / math.sqrt(n)
    h = stats.t.ppf(0.5 + conf / 2, n - 1) * se
    return {"est": float(d.mean()), "lo": float(d.mean() - h), "hi": float(d.mean() + h), "n": n}


def amdahl(frac: float, speedup: float) -> float:
    """Whole-step speedup when only a fraction `frac` of the step speeds up by `speedup`."""
    return 1.0 / ((1.0 - frac) + frac / speedup)


def lag1(x) -> float:
    x = np.asarray(x, dtype=float) - np.mean(x)
    return float((x[1:] * x[:-1]).sum() / (x * x).sum())


def acceptance(logs) -> float | None:
    drafted = sum(l.tokens_drafted or 0 for l in logs)
    return sum(l.tokens_accepted or 0 for l in logs) / drafted if drafted else None


# ---------------------------------------------------------------- load

def io_steps(run: str) -> set[int]:
    """Steps whose time/other_s includes a resume-state save or an export."""
    tc = json.loads((R.run_dir(run) / "config.json").read_text())["train"]
    every = tc.get("resume_every", 0)
    saves = {s for s in range(1, tc["steps"] + 1) if every and (s % every == 0 or s == tc["steps"])}
    return saves | set(tc.get("export_steps", []))


def load() -> tuple[list[int], dict]:
    """Per-step rows for both arms over the steps they share."""
    metrics = {arm: {r["step"]: r for r in R.load_metrics(run)} for arm, run in ARMS.items()}
    steps = sorted(set.intersection(*(set(m) for m in metrics.values())))
    data = {}
    for arm, run in ARMS.items():
        rows = {}
        for s in steps:
            m = metrics[arm][s]
            logs, t0 = R.load_engine_log(run, s)
            ps = phase_split(logs, t0, C.ROLLOUTS_PER_STEP, C.TAIL_ACTIVE_FRACTION)
            # The loop logged the same phase_split; a mismatch means the logs and metrics disagree.
            assert abs(ps["full_s"] - m["time/rollout_full_batch_s"]) < 1e-6, (arm, s)
            assert abs(ps["tail_s"] - m["time/rollout_tail_s"]) < 1e-6, (arm, s)
            tokens = ps["full_tokens"] + ps["tail_tokens"]
            assert tokens == m["train/resp_tokens"], (arm, s)
            row = components(m, ps["full_s"], ps["tail_s"])
            row.update({
                "tokens": tokens, "full_tokens": ps["full_tokens"], "tail_tokens": ps["tail_tokens"],
                "tok_s": tokens / m["time/rollout_s"],
                "full_tok_s": ps["full_tokens"] / ps["full_s"],
                "tail_tok_s": ps["tail_tokens"] / ps["tail_s"] if ps["tail_s"] > 0 else None,
                "mean_len": m["len/mean"], "reward": m["reward/mean"], "trunc": m["len/truncation_rate"],
                "train_tok_s": m["train/tokens_per_s"], "acceptance": acceptance(logs),
            })
            rows[s] = row
        data[arm] = rows
    return steps, data


# ---------------------------------------------------------------- analysis

def analyse(steps: list[int], data: dict) -> dict:
    v, s = data["vLLM"], data["SparseSpec"]
    col = lambda d, k, ss=steps: [d[i][k] for i in ss]  # noqa: E731
    skip = io_steps(ARMS["vLLM"]) | io_steps(ARMS["SparseSpec"])
    noio = [i for i in steps if i not in skip]

    swap_num = col(v, "step")
    swap_den = [v[i]["step"] - v[i]["rollout"] - v[i]["sync"] + s[i]["rollout"] + s[i]["sync"] for i in steps]
    defs = {
        "whole_step": (col(v, "step"), col(s, "step"), steps),
        "whole_step_noio": (col(v, "step", noio), col(s, "step", noio), noio),
        "core": (col(v, "core"), col(s, "core"), steps),
        "engine_swap": (swap_num, swap_den, steps),
        "rollout": (col(v, "rollout"), col(s, "rollout"), steps),
        "rollout_full": (col(v, "rollout_full"), col(s, "rollout_full"), steps),
        "rollout_tail": (col(v, "rollout_tail"), col(s, "rollout_tail"), steps),
    }
    speedup = {}
    for name, (num, den, ss) in defs.items():
        r = np.asarray(num) / np.asarray(den)
        speedup[name] = {"ratio_of_totals": ratio_of_totals_ci(num, den), "geo_mean": geo_mean_ci(r),
                         "median": float(np.median(r)), "min": float(r.min()), "max": float(r.max()),
                         "lag1_autocorr": lag1(r), "steps": ss,
                         "vllm_total_s": float(sum(num)), "sparsespec_total_s": float(sum(den))}

    # Throughput ratios correct for the arms drawing different lengths at the same step.
    throughput = {}
    for k in ("tok_s", "full_tok_s", "tail_tok_s"):
        pairs = [(s[i][k], v[i][k]) for i in steps if s[i][k] and v[i][k]]
        throughput[k] = geo_mean_ci([a / b for a, b in pairs])
    throughput["tokens_total"] = {"vLLM": int(sum(col(v, "tokens"))), "SparseSpec": int(sum(col(s, "tokens")))}
    throughput["tok_s_pooled"] = {arm: float(sum(col(d, "tokens")) / sum(d[i]["rollout_full"] + d[i]["rollout_tail"] for i in steps))
                                  for arm, d in data.items()}

    breakdown = {arm: {k: float(np.mean(col(d, k))) for k in COMPONENTS + ("rollout", "core", "step")} for arm, d in data.items()}
    saved = {k: breakdown["vLLM"][k] - breakdown["SparseSpec"][k] for k in COMPONENTS + ("step",)}

    # Amdahl check: the step speedup that the rollout speedup alone predicts.
    frac = sum(col(v, "rollout")) / sum(col(v, "step"))
    s_roll = speedup["rollout"]["ratio_of_totals"]["est"]
    amd = {"rollout_share_vllm": frac, "rollout_speedup": s_roll, "predicted_step_speedup": amdahl(frac, s_roll),
           "observed_whole_step": speedup["whole_step"]["ratio_of_totals"]["est"],
           "observed_engine_swap": speedup["engine_swap"]["ratio_of_totals"]["est"],
           "ceiling_infinite_rollout_speedup": 1 / (1 - frac)}

    # Does the per-step gain depend on how long that step's responses were?
    mean_len = [(v[i]["mean_len"] + s[i]["mean_len"]) / 2 for i in steps]
    tail_share = [v[i]["rollout_tail"] / (v[i]["rollout_full"] + v[i]["rollout_tail"]) for i in steps]
    tok_ratio = [s[i]["tok_s"] / v[i]["tok_s"] for i in steps]
    time_ratio = [v[i]["rollout"] / s[i]["rollout"] for i in steps]
    sp = lambda x, y: {"rho": float(stats.spearmanr(x, y).statistic), "p": float(stats.spearmanr(x, y).pvalue)}  # noqa: E731
    slope = stats.linregress(np.asarray(mean_len) / 1000, tok_ratio)
    dependence = {
        "tok_s_ratio_vs_mean_len": sp(mean_len, tok_ratio),
        "time_ratio_vs_mean_len": sp(mean_len, time_ratio),
        "tok_s_ratio_vs_vllm_tail_share": sp(tail_share, tok_ratio),
        "tok_s_ratio_vs_acceptance": sp([s[i]["acceptance"] for i in steps], tok_ratio),
        "tok_s_ratio_per_1k_tokens": {"slope": float(slope.slope), "intercept": float(slope.intercept), "r2": float(slope.rvalue ** 2)},
    }

    match = {k: paired_diff_ci(col(s, k), col(v, k)) for k in ("reward", "mean_len", "trunc", "tokens")}
    match["train_tok_s_ratio"] = geo_mean_ci([s[i]["train_tok_s"] / v[i]["train_tok_s"] for i in steps])
    acc = [s[i]["acceptance"] for i in steps]

    return {"steps": steps, "io_steps_excluded": sorted(skip & set(steps)), "speedup": speedup, "throughput": throughput,
            "breakdown_mean_s": breakdown, "saved_mean_s": saved, "amdahl": amd, "dependence": dependence,
            "training_match_sparsespec_minus_vllm": match,
            "acceptance": {"mean": float(np.mean(acc)), "min": float(min(acc)), "max": float(max(acc))},
            "per_step": {arm: {str(i): d[i] for i in steps} for arm, d in data.items()}}


# ---------------------------------------------------------------- figures

def _style(ax, grid_axis="y"):
    ax.spines[["top", "right"]].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8.5)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _save(fig, name):
    (ROOT / "figures").mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / "figures" / f"{name}.{ext}", dpi=200, bbox_inches="tight")


def fig_breakdown(res: dict):
    import matplotlib.pyplot as plt
    b = res["breakdown_mean_s"]
    rows = [("Whole step", lambda d: d["step"]),
            ("Rollout: full batch", lambda d: d["rollout_full"]),
            ("Rollout: tail", lambda d: d["rollout_tail"]),
            ("Trainer fwd + bwd", lambda d: d["train"]),
            ("Weight sync", lambda d: d["sync"]),
            ("Other (reward, I/O, saves)", lambda d: d["other"] + d["reward"] + d["rollout_overhead"] + d["residual"])]
    fig, ax = plt.subplots(figsize=(6.6, 3.3))
    h = 0.38
    xmax = max(f(b[a]) for _, f in rows for a in ARM_COLOR)
    for i, (label, f) in enumerate(rows):
        for j, arm in enumerate(ARM_COLOR):
            y = i + (j - 0.5) * (h + 0.04)
            val = f(b[arm])
            ax.barh(y, val, height=h, color=ARM_COLOR[arm], label=arm if i == 0 else None)
            ax.text(val + xmax * 0.012, y, f"{val:.1f} s", va="center", fontsize=7.5, color=INK)
        r = f(b["vLLM"]) / f(b["SparseSpec"])
        ax.text(xmax * 1.34, i, f"{r:.2f}×", va="center", ha="right", fontsize=8.5, color=INK,
                fontweight="bold" if i == 0 else "normal")
    ax.text(xmax * 1.34, -0.75, "vLLM ÷ SparseSpec", ha="right", va="center", fontsize=7.5, color=MUTED)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, xmax * 1.36)
    ax.set_xlabel("Mean seconds per GRPO step (steps 1–30)", color=INK, fontsize=9)
    _style(ax, "x")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="lower left", bbox_to_anchor=(0.0, 1.0))
    fig.tight_layout()
    _save(fig, "rq3_breakdown")
    plt.close(fig)


def fig_per_step(res: dict):
    import matplotlib.pyplot as plt
    steps = res["steps"]
    v, s = res["per_step"]["vLLM"], res["per_step"]["SparseSpec"]
    roll = [v[str(i)]["rollout"] / s[str(i)]["rollout"] for i in steps]
    whole = [v[str(i)]["step"] / s[str(i)]["step"] for i in steps]
    mean_len = [(v[str(i)]["mean_len"] + s[str(i)]["mean_len"]) / 2 for i in steps]
    tok = [s[str(i)]["tok_s"] / v[str(i)]["tok_s"] for i in steps]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.2, 3.3), gridspec_kw={"width_ratios": [1.35, 1]})
    for key, ys, mk, fill in (("rollout", roll, "o", INK), ("whole_step", whole, "o", "white")):
        g = res["speedup"][key]["geo_mean"]
        a1.axhspan(g["lo"], g["hi"], color=GRID, alpha=0.7 if key == "rollout" else 0.45, linewidth=0)
        a1.axhline(g["est"], color=INK if key == "rollout" else MUTED, linewidth=1, linestyle="-" if key == "rollout" else "--")
        a1.plot(steps, ys, mk, ms=5.5, mfc=fill, mec=INK, mew=1.1, linestyle="none",
                label=f"{'Rollout' if key == 'rollout' else 'Whole step'}: {g['est']:.2f}× [{g['lo']:.2f}, {g['hi']:.2f}]")
    a1.axhline(1, color=MUTED, linewidth=0.8)
    exports = set(json.loads((R.run_dir(ARMS["vLLM"]) / "config.json").read_text())["train"]["export_steps"])
    for i in res["io_steps_excluded"]:
        a1.annotate("vLLM export" if i in exports else "state save", (i, v[str(i)]["step"] / s[str(i)]["step"]), xytext=(0, -11), textcoords="offset points",
                    ha="center", fontsize=6.5, color=MUTED)
    a1.set_xlabel("GRPO step (same prompt batch in both arms)", color=INK, fontsize=9)
    a1.set_ylabel("Speedup, vLLM ÷ SparseSpec time", color=INK, fontsize=9)
    a1.set_title("Per-step speedup; lines = geometric mean, bands = 95% CI", loc="left", fontsize=9.5, color=INK)
    a1.legend(frameon=False, fontsize=7.5, loc="upper left")
    a1.set_ylim(0.85, max(roll + whole) * 1.12)
    _style(a1)

    d = res["dependence"]["tok_s_ratio_per_1k_tokens"]
    rho = res["dependence"]["tok_s_ratio_vs_mean_len"]["rho"]
    a2.plot(np.asarray(mean_len) / 1000, tok, "o", ms=5.5, mfc=INK, mec="white", mew=0.8)
    xs = np.linspace(min(mean_len), max(mean_len), 2) / 1000
    a2.plot(xs, d["intercept"] + d["slope"] * xs, color=MUTED, linewidth=1)
    a2.axhline(1, color=MUTED, linewidth=0.8)
    a2.text(0.03, 0.95, f"Spearman ρ = {rho:.2f}\n+{d['slope']:.2f}× per 1K tokens", transform=a2.transAxes, va="top",
            fontsize=7.5, color=INK)
    a2.set_xlabel("Mean response length at that step (K tokens, both arms)", color=INK, fontsize=9)
    a2.set_ylabel("Rollout tokens/s, SparseSpec ÷ vLLM", color=INK, fontsize=9)
    a2.set_title("Gain grows with response length", loc="left", fontsize=9.5, color=INK)
    _style(a2, "both")
    fig.tight_layout()
    _save(fig, "rq3_per_step")
    plt.close(fig)


def main():
    import matplotlib
    matplotlib.use("Agg")
    steps, data = load()
    res = analyse(steps, data)
    out = ROOT / "analysis" / "out" / "rq3_speedup.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    fig_breakdown(res)
    fig_per_step(res)

    print(f"steps {steps[0]}-{steps[-1]}; I/O steps left out of whole_step_noio: {res['io_steps_excluded']}")
    for k, d in res["speedup"].items():
        t, g = d["ratio_of_totals"], d["geo_mean"]
        print(f"  {k:16s} totals {t['est']:.3f} [{t['lo']:.3f}, {t['hi']:.3f}]   geo-mean {g['est']:.3f} [{g['lo']:.3f}, {g['hi']:.3f}]"
              f"   range {d['min']:.2f}-{d['max']:.2f}  lag1 {d['lag1_autocorr']:+.2f}"
              f"   totals {d['vllm_total_s'] / 60:.1f} vs {d['sparsespec_total_s'] / 60:.1f} min")
    print("throughput (SparseSpec ÷ vLLM):", {k: round(v["est"], 3) for k, v in res["throughput"].items() if "est" in v})
    print("breakdown (mean s):")
    for k in COMPONENTS + ("step",):
        print(f"  {k:16s} vLLM {res['breakdown_mean_s']['vLLM'][k]:7.2f}  SparseSpec {res['breakdown_mean_s']['SparseSpec'][k]:7.2f}"
              f"  saved {res['saved_mean_s'][k]:+7.2f}")
    print("amdahl:", {k: round(v, 3) for k, v in res["amdahl"].items()})
    print("dependence:", json.dumps(res["dependence"]))
    print("training match:", json.dumps(res["training_match_sparsespec_minus_vllm"]))
    print("acceptance:", res["acceptance"])


if __name__ == "__main__":
    main()
