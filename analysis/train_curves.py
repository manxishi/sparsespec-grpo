"""Training curves: the 100-step vLLM baseline, with the 30-step SparseSpec arm overlaid.

Two figures:
  train_curves       per-step metrics.jsonl: reward, mean length, truncation, entropy, grad norm and the
                     vLLM-vs-trainer log-prob gap. Thin lines are per-step values; thick lines are a
                     centred 11-step rolling mean (drawn only where the full window exists). Per-step
                     reward mostly reflects which 16 prompts landed in the batch, so judge learning
                     from the evals and drift, not from this curve.
  train_evals_drift  fixed-prompt evals at checkpoints 0/25/50/75/100 and the policy drift
                     KL(pi_0 || pi_k). MATH-500 is one sample per problem (Wilson 95% CI, n = 500; each
                     checkpoint's own interval, so it overstates the uncertainty of a change between
                     checkpoints, which are scored on the same problems);
                     AIME24 is 30 problems x 8 samples with no per-sample outputs saved, so it gets no
                     error bar (about +-3 points per docs/baseline/RESULTS.md). KL per token is
                     estimated on 200 fixed step-0 samples as sum(logp_0 - logp_k) / tokens, with a
                     bootstrap 95% CI over the 200 sequences.

The SparseSpec arm has no exports, evals or drift (it ran 30 steps with no checkpoints), and its
`train/vllm_logprob_gap` is NaN because the engine returns no sampled log-probabilities.

    PYTHONPATH=. python analysis/train_curves.py
Writes analysis/out/train_curves.json and figures/train_{curves,evals_drift}.{pdf,png}.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from ssgrpo import results as R

ROOT = Path(__file__).resolve().parent.parent
ARMS = {"vLLM": R.BASELINE_RUN, "SparseSpec": "sparsespec-seed0"}
ARM_COLOR = {"vLLM": "#2a78d6", "SparseSpec": "#eb6834"}
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e6e5e0"
WINDOW = 11
N_BOOT = 10_000

PANELS = (  # key, title, scale, unit
    ("reward/mean", "Training reward (fraction correct)", 1, ""),
    ("len/mean", "Mean response length (K tokens)", 1e-3, ""),
    ("len/truncation_rate", "Responses at the 16K cap (%)", 100, ""),
    ("train/entropy", "Policy entropy (nats/token)", 1, ""),
    ("train/grad_norm", "Gradient norm (before clipping)", 1, ""),
    ("train/vllm_logprob_gap", "Engine vs trainer log-prob gap (nats/token)", 1, ""),
)


# ---------------------------------------------------------------- pure helpers (tested)

def rolling_mean(x, window: int = WINDOW) -> list[float | None]:
    """Centred rolling mean; None where the full window does not fit or contains a NaN."""
    h = window // 2
    out = []
    for i in range(len(x)):
        w = x[i - h : i + h + 1] if i - h >= 0 else []
        ok = len(w) == window and all(v is not None and not math.isnan(v) for v in w)
        out.append(sum(w) / window if ok else None)
    return out


def wilson(k: float, n: int, z: float = 1.959964) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def kl_per_token(lp0, lpk, ntok) -> float:
    """KL(pi_0 || pi_k) per token from samples of pi_0: mean over tokens of log pi_0 - log pi_k."""
    return float((np.sum(lp0) - np.sum(lpk)) / np.sum(ntok))


def kl_bootstrap(lp0, lpk, ntok, n_boot: int = N_BOOT, seed: int = 0) -> tuple[float, float]:
    lp0, lpk, ntok = (np.asarray(a, dtype=float) for a in (lp0, lpk, ntok))
    idx = np.random.default_rng(seed).integers(0, len(lp0), size=(n_boot, len(lp0)))
    boot = (lp0[idx].sum(1) - lpk[idx].sum(1)) / ntok[idx].sum(1)
    return float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))


# ---------------------------------------------------------------- data

def load_curves() -> dict:
    out = {}
    for arm, run in ARMS.items():
        rows = R.load_metrics(run)
        out[arm] = {"step": [r["step"] for r in rows]}
        for key, *_ in PANELS + (("reward/frac_groups_all_equal",),):
            out[arm][key] = [float(r[key]) if r.get(key) is not None else float("nan") for r in rows]
    return out


def load_evals_drift() -> dict:
    evals = R.load_evals(R.BASELINE_RUN)
    drift = json.loads((R.run_dir(R.BASELINE_RUN) / "drift" / "drift.json").read_text())
    summ = drift["_summary"]
    base = drift["0"]
    rows = []
    for step in sorted(evals):
        e = evals[step]
        lo, hi = wilson(e["math500/pass@1"] * 500, 500)
        d = drift[str(step)]
        kl = kl_per_token(base["seq_logprob"], d["seq_logprob"], base["seq_ntok"])
        assert abs(kl - summ[str(step)]["kl_per_token"]) < 1e-9, step  # matches the committed summary
        klo, khi = kl_bootstrap(base["seq_logprob"], d["seq_logprob"], base["seq_ntok"]) if step else (0.0, 0.0)
        rows.append({"step": step, "math500": e["math500/pass@1"], "math500_ci": [lo, hi],
                     "math500_trunc": e["math500/truncation_rate"], "aime24": e["aime24/avg@8"],
                     "aime24_trunc": e["aime24/truncation_rate"], "kl_per_token": kl, "kl_ci": [klo, khi],
                     "kl_per_seq_mean": summ[str(step)]["kl_per_seq_mean"]})
    return {"rows": rows, "n_drift_samples": drift["_meta"]["n_samples"], "n_drift_tokens": drift["_meta"]["n_tokens"]}


def block_means(curves: dict, steps=(1, 30)) -> dict:
    """Means over the shared steps, per arm, for the text."""
    out = {}
    for arm, d in curves.items():
        sel = [i for i, s in enumerate(d["step"]) if steps[0] <= s <= steps[1]]
        out[arm] = {k: float(np.nanmean([d[k][i] for i in sel])) if not all(math.isnan(d[k][i]) for i in sel) else None
                    for k in d if k != "step"}
    return out


# ---------------------------------------------------------------- figures

def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _save(fig, name):
    (ROOT / "figures").mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / "figures" / f"{name}.{ext}", dpi=200, bbox_inches="tight")


def fig_curves(curves: dict):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.4), sharex=True)
    for ax, (key, title, scale, _) in zip(axes.flat, PANELS):
        for arm, d in curves.items():
            y = [v * scale for v in d[key]]
            if all(math.isnan(v) for v in y):
                continue
            ax.plot(d["step"], y, color=ARM_COLOR[arm], linewidth=0.8, alpha=0.45)
            rm = rolling_mean(y)
            ax.plot(d["step"], [np.nan if v is None else v for v in rm], color=ARM_COLOR[arm], linewidth=2)
        if key == "train/vllm_logprob_gap":
            ax.text(0.98, 0.06, "SparseSpec: not logged", transform=ax.transAxes, ha="right", fontsize=7, color=MUTED)
        ax.set_title(title, loc="left", fontsize=9, color=INK)
        _style(ax)
    for ax in axes[1]:
        ax.set_xlabel("GRPO step", color=INK, fontsize=9)
    axes[0, 0].set_xlim(0, 101)
    handles = [Line2D([], [], color=ARM_COLOR[a], linewidth=2, label=f"{a} ({len(curves[a]['step'])} steps)") for a in curves]
    handles.append(Line2D([], [], color=MUTED, linewidth=0.8, alpha=0.6, label="thin: per step; thick: 11-step rolling mean"))
    fig.legend(handles=handles, frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout()
    _save(fig, "train_curves")
    plt.close(fig)


def fig_evals_drift(ed: dict):
    import matplotlib.pyplot as plt
    rows = ed["rows"]
    steps = [r["step"] for r in rows]
    c = ARM_COLOR["vLLM"]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.0))
    a = axes[0]
    y = [100 * r["math500"] for r in rows]
    err = [[100 * (r["math500"] - r["math500_ci"][0]) for r in rows], [100 * (r["math500_ci"][1] - r["math500"]) for r in rows]]
    a.errorbar(steps, y, yerr=err, color=c, marker="o", ms=5, linewidth=2, capsize=3, elinewidth=1)
    a.set_title("MATH-500 pass@1 (%), 95% CI", loc="left", fontsize=9, color=INK)
    a.set_ylim(80, 95)
    a = axes[1]
    a.plot(steps, [100 * r["aime24"] for r in rows], color=c, marker="o", ms=5, linewidth=2)
    a.set_title("AIME24 avg@8 (%), 30 problems × 8", loc="left", fontsize=9, color=INK)
    a.set_ylim(25, 45)
    a = axes[2]
    y = [1e3 * r["kl_per_token"] for r in rows]
    err = [[1e3 * (r["kl_per_token"] - r["kl_ci"][0]) for r in rows], [1e3 * (r["kl_ci"][1] - r["kl_per_token"]) for r in rows]]
    a.errorbar(steps, y, yerr=err, color=c, marker="o", ms=5, linewidth=2, capsize=3, elinewidth=1)
    a.set_title("Drift KL(π₀‖π_k) (10⁻³ nats/token), 95% CI", loc="left", fontsize=9, color=INK)
    a.set_ylim(bottom=0)
    for a in axes:
        a.set_xticks(steps)
        a.set_xlabel("Checkpoint (GRPO step)", color=INK, fontsize=9)
        _style(a)
    fig.suptitle("vLLM baseline: fixed-prompt evals (T = 0.6) and policy drift", x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    _save(fig, "train_evals_drift")
    plt.close(fig)


def main():
    import matplotlib
    matplotlib.use("Agg")
    curves = load_curves()
    ed = load_evals_drift()
    blocks = block_means(curves)
    out = ROOT / "analysis" / "out" / "train_curves.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"means_steps_1_30": blocks, "evals_drift": ed}, indent=1))
    fig_curves(curves)
    fig_evals_drift(ed)
    print("means over steps 1-30:")
    for k in blocks["vLLM"]:
        print(f"  {k:30s} vLLM {blocks['vLLM'][k]}  SparseSpec {blocks['SparseSpec'][k]}")
    for r in ed["rows"]:
        print(f"  ckpt {r['step']:3d}  MATH-500 {r['math500']:.3f} [{r['math500_ci'][0]:.3f}, {r['math500_ci'][1]:.3f}]"
              f"  AIME24 {r['aime24']:.3f}  KL/token {r['kl_per_token']:.5f} [{r['kl_ci'][0]:.5f}, {r['kl_ci'][1]:.5f}]")


if __name__ == "__main__":
    main()
