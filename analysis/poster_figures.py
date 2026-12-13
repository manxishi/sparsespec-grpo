"""Poster figures: one figure per research question, in the shared style, at poster scale.

Reads only committed outputs (each owner's analysis/out/*.json, results/*/meta.json and engine
logs), so it never re-derives a number differently from the owner's analysis. Colour = engine
(analysis/plotstyle.py): vLLM blue, SparseSpec orange, speculation-off aqua.

  poster_rollout     intro / RQ1: active sequences over one rollout (training step 1, in-loop),
                     vLLM vs SparseSpec; the dashed line is the tail threshold (32 of 128)
  poster_rq1         RQ1: SparseSpec tokens/s relative to vLLM vs batch size, one line per length
                     cap; aqua band = speculation-off engine (min-max over the three caps)
  poster_sparsespec  SparseSpec block: one draft-and-verify round as a diagram (no data)
  poster_rq2         RQ2: draft acceptance at checkpoints 0/50/100 (T = 1.0 and 0.65), and by
                     position in the response (four training batches)
  poster_rq3         RQ3: mean seconds per GRPO step by component, steps 1-30, with ratios
  poster_rq3_length  RQ3: per-step rollout tokens/s ratio vs mean response length
  poster_rq4         RQ4: equivalence tests, difference / margin with 90% CI

    PYTHONPATH=. python analysis/poster_figures.py
Writes figures/poster_*.{pdf,png}.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from analysis import plotstyle as ps
from ssgrpo import config as C
from ssgrpo import results as R

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "analysis" / "out"
V, S, OFF = ps.ARM["vLLM"], ps.ARM["SparseSpec"], ps.ARM["SparseSpec, no spec."]
INK, MUTED = ps.INK, ps.MUTED
W = 7.0  # inches; the poster shows these about 10 in wide


def _load(name: str):
    return json.loads((OUT / f"{name}.json").read_text())


# ---------------------------------------------------------------- intro: the rollout tail
def fig_rollout(step: int = 1) -> dict:
    total = C.ROLLOUTS_PER_STEP
    fig, ax = plt.subplots(figsize=(W, 3.4))
    out = {}
    for arm, run, col in (("vLLM", R.BASELINE_RUN, V), ("SparseSpec", "sparsespec-seed0", S)):
        logs, t0 = R.load_engine_log(run, step)
        t = [lg.t - t0 for lg in logs]
        ax.plot(t, [lg.active_seqs for lg in logs], color=col, linewidth=2.6, label=f"{arm}: done at {t[-1]:.0f} s")
        out[arm] = t[-1]
        ax.plot([t[-1]], [0], "o", color=col, ms=7, clip_on=False)
    thr = C.TAIL_ACTIVE_FRACTION * total
    ax.axhline(thr, color=MUTED, linestyle="--", linewidth=1.2)
    ax.text(max(out.values()) * 1.17, thr + 3, f"tail: < {thr:.0f} of {total} left", color=MUTED, fontsize=12, ha="right")
    ax.legend(frameon=False, loc="upper right")
    ax.set_xlabel("Seconds since the rollout started", color=INK)
    ax.set_ylabel("Sequences still generating", color=INK)
    ax.set_ylim(0, total + 6)
    ax.set_xlim(0, max(out.values()) * 1.18)
    ps.style(ax)
    ps.title(ax, f"One GRPO rollout (step {step}: 16 prompts × 8 samples)")
    ps.save(fig, "poster_rollout")
    return out


# ---------------------------------------------------------------- SparseSpec block (diagram)
def fig_sparsespec() -> None:
    """One SparseSpec round: 8 drafts with sparse attention, then one full-attention check.

    A schematic, not data. The example outcome (6 accepted, the 7th rejected and replaced by a
    redrawn token, the 8th dropped) is illustrative; the measured mean is in the RQ2 block. The
    cache is prompt + response; a draft reads max(128, 5%) of it: the newest positions plus the
    ones the previous check attended to most.
    """
    from matplotlib.patches import Rectangle

    fig, ax = plt.subplots(figsize=(W, 1.8))
    ax.set_xlim(0, 100)
    ax.set_ylim(-3.3, 23.7)
    ax.axis("off")
    x0, bw, gap, k = 21.0, 5.0, 1.0, 8
    x1 = x0 + k * bw + (k - 1) * gap
    xr = x1 + 2.5  # notes to the right of the boxes
    xs = [x0 + i * (bw + gap) for i in range(k)]

    def label(y, head, sub):
        ax.text(x0 - 2.5, y + 1.3, head, ha="right", va="center", color=INK, fontsize=13.5, fontweight="bold")
        ax.text(x0 - 2.5, y - 1.7, sub, ha="right", va="center", color=MUTED, fontsize=11.5)

    # row 1: the KV cache, with the few positions a draft reads
    n, read = 60, (10, 31, 58, 59)  # two picked by attention, plus the newest positions
    cw = (x1 - x0) / n
    for i in range(n):
        ax.add_patch(Rectangle((x0 + i * cw, 19.8), cw, 3.2, facecolor=S if i in read else ps.GRID, edgecolor="white", linewidth=0.6))
    label(21.4, "KV cache", "prompt + response")
    ax.text(xr, 21.4, "a draft reads about 5%", ha="left", va="center", color=MUTED, fontsize=11.5)

    # row 2: eight drafted tokens
    for i, x in enumerate(xs):
        ax.add_patch(Rectangle((x, 10.4), bw, 5.6, facecolor=ps.tint(S, 0.78), edgecolor=S, linewidth=1.4))
        ax.text(x + bw / 2, 13.2, str(i + 1), ha="center", va="center", color=INK, fontsize=12.5)
    label(13.2, "8 draft tokens", "sparse attention → q")

    # row 3: one verification pass over all eight
    marks = ["accept"] * 6 + ["reject", "drop"]
    for x, m in zip(xs, marks):
        if m == "accept":
            ax.add_patch(Rectangle((x, 1.0), bw, 5.6, facecolor=S, edgecolor=S, linewidth=1.4))
            ax.plot([x + 1.4, x + 2.2, x + 3.7], [3.8, 2.7, 5.1], color="white", linewidth=2.6, solid_capstyle="round")
        elif m == "reject":
            ax.add_patch(Rectangle((x, 1.0), bw, 5.6, facecolor="white", edgecolor=INK, linewidth=1.6))
            ax.plot([x + 1.6, x + 3.4], [2.6, 5.0], color=INK, linewidth=2.4, solid_capstyle="round")
            ax.plot([x + 1.6, x + 3.4], [5.0, 2.6], color=INK, linewidth=2.4, solid_capstyle="round")
        else:
            ax.add_patch(Rectangle((x, 1.0), bw, 5.6, facecolor=ps.GRID, edgecolor=MUTED, linewidth=1.2, linestyle=(0, (3, 2))))
    label(3.8, "1 check", "full attention → p")
    ax.text(xr, 5.3, "accept with min(1, p/q):", ha="left", va="center", color=MUTED, fontsize=11.5)
    ax.text(xr, 2.3, "same distribution in theory", ha="left", va="center", color=INK, fontsize=11.5)
    ax.text((xs[0] + xs[5] + bw) / 2, -1.5, "accepted", ha="center", va="center", color=INK, fontsize=11.5)
    ax.text(xs[6] + bw / 2, -1.5, "replaced", ha="center", va="center", color=INK, fontsize=11.5)
    ax.text(xs[7] + bw / 2 + 0.6, -1.5, "dropped", ha="left", va="center", color=MUTED, fontsize=11.5)

    for y_from, y_to in ((19.4, 16.5), (10.0, 7.1)):
        ax.annotate("", xy=((x0 + x1) / 2, y_to), xytext=((x0 + x1) / 2, y_from), arrowprops={"arrowstyle": "-|>", "color": MUTED, "linewidth": 1.4})
    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    ps.save(fig, "poster_sparsespec")


# ---------------------------------------------------------------- RQ1
def fig_rq1() -> None:
    d = _load("rq1_sweep")
    bs = (32, 64, 128, 256)
    x = np.arange(len(bs))
    fig, ax = plt.subplots(figsize=(W, 3.2))
    off = np.array([[d["SparseSpec, no spec."][f"bs{b}-cap{c}k"]["tokps_ratio"] for c in (4, 8, 16)] for b in bs])
    ax.fill_between(x, off.min(1), off.max(1), color=ps.tint(OFF, 0.6), linewidth=0, zorder=1)
    ax.text(x[-1] + 0.12, off[-1].mean(), "speculation off\n(all caps)", color=INK, fontsize=12, va="center")
    ax.axhline(1, color=MUTED, linewidth=1.1)
    for cap, ls, mk in ((16, "-", "o"), (8, "--", "s"), (4, ":", "D")):
        ys = [d["SparseSpec"][f"bs{b}-cap{cap}k"]["tokps_ratio"] for b in bs]
        ax.plot(x, ys, color=S, linestyle=ls, marker=mk, mfc=S if cap == 16 else "white", mew=1.8, zorder=3)
        ax.text(x[-1] + 0.12, ys[-1], f"{cap}K cap", color=INK, fontsize=12.5, va="center")
    ax.set_xticks(x, [str(b) for b in bs])
    ax.set_xlim(-0.25, len(bs) - 1 + 0.95)
    ax.set_xlabel("Sequences per rollout (batch size)", color=INK)
    ax.set_ylabel("SparseSpec tokens/s ÷ vLLM", color=INK)
    ps.style(ax)
    ps.title(ax, "Faster with bigger batches and longer responses")
    ps.save(fig, "poster_rq1")


# ---------------------------------------------------------------- RQ2
def fig_rq2() -> None:
    acc = _load("rq2_acceptance")
    tb = _load("rq2_training_batches")
    # W wide like the other panels (it was 1.25 W, which made its type the smallest on the poster)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 2.25), gridspec_kw={"width_ratios": [1, 1.25]})
    for temp, ls, mfc, dx in ((1.0, "-", S, -2.5), (0.65, "--", "white", 2.5)):  # dx: nudge apart, values overlap
        rows = sorted((r for r in acc if r["temperature"] == temp), key=lambda r: r["checkpoint"])
        a1.plot([r["checkpoint"] + dx for r in rows], [r["phases"]["all"]["acceptance"] for r in rows], color=S, linestyle=ls,
                marker="o", mfc=mfc, mew=1.8, label=f"T = {temp:g}")
    a1.set_ylim(0.5, 1.0)
    a1.set_yticks([0.6, 0.8, 1.0])  # pinned: the short panel would otherwise tick at 0.50/0.75/1.00
    a1.set_xticks([0, 50, 100])
    a1.set_xlabel("Policy checkpoint (GRPO step)", color=INK)
    a1.set_ylabel("Accepted ÷\ndrafted tokens", color=INK)
    a1.legend(frameon=False, loc="upper left", ncol=2, handlelength=1.6, columnspacing=1.0, borderaxespad=0.2)
    ps.style(a1)
    ps.title(a1, "Flat across training")
    curves = []
    for r in tb:
        bp = r["by_position"]
        # geometric bin centre; the first bin starts at 0, so use its arithmetic centre (40, not 9)
        mids = [np.sqrt(b["from"] * b["to"]) if b["from"] else b["to"] / 2 for b in bp]
        ys = [b["acceptance"] for b in bp]
        curves.append(ys)
        a2.plot(mids, ys, color=ps.tint(S, 0.45), linewidth=1.4)
    a2.plot(mids, np.mean(curves, 0), color=S, linewidth=3, marker="o")
    a2.set_xscale("log")
    a2.set_ylim(0.5, 1.0)
    a2.set_yticks([0.6, 0.8, 1.0])
    a2.set_xlabel("Tokens into the response", color=INK)
    a2.text(0.97, 0.95, "thin: 4 training batches\nthick: mean", transform=a2.transAxes, ha="right", va="top", fontsize=12, color=MUTED)
    ps.style(a2)
    ps.title(a2, "Depends on position in the response")
    fig.tight_layout()
    ps.save(fig, "poster_rq2")


# ---------------------------------------------------------------- RQ3
def fig_rq3() -> None:
    res = _load("rq3_speedup")
    b = res["breakdown_mean_s"]
    other = lambda a: b[a]["other"] + b[a]["reward"] + b[a]["rollout_overhead"] + b[a]["residual"]  # noqa: E731
    rows = [("Whole GRPO step", lambda a: b[a]["step"]), ("Rollout: full batch", lambda a: b[a]["rollout_full"]),
            ("Rollout: tail", lambda a: b[a]["rollout_tail"]), ("Trainer", lambda a: b[a]["train"]),
            ("Weight sync", lambda a: b[a]["sync"]), ("Other (reward, I/O)", other)]
    fig, ax = plt.subplots(figsize=(W, 3.4))
    h = 0.38
    xmax = max(f(a) for _, f in rows for a in ("vLLM", "SparseSpec"))
    for i, (name, f) in enumerate(rows):
        for j, (arm, col) in enumerate((("vLLM", V), ("SparseSpec", S))):
            val = f(arm)
            ax.barh(i + (j - 0.5) * h, val, height=h * 0.92, color=col, label=arm if i == 0 else None)
        r = f("vLLM") / f("SparseSpec")
        ax.text(xmax * 1.3, i, f"{r:.2f}×", va="center", ha="right", color=INK, fontsize=14, fontweight="bold" if i == 0 else "normal")
    ax.text(xmax * 1.3, -0.85, "vLLM ÷ SparseSpec", ha="right", va="center", fontsize=12, color=MUTED)
    ax.set_yticks(range(len(rows)), [n for n, _ in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, xmax * 1.32)
    ax.set_xlabel("Mean seconds per GRPO step (steps 1–30)", color=INK)
    ps.style(ax, "x")
    ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0.0, 1.0))
    ps.save(fig, "poster_rq3")

    v, s = res["per_step"]["vLLM"], res["per_step"]["SparseSpec"]
    steps = res["steps"]
    mean_len = np.array([(v[str(i)]["mean_len"] + s[str(i)]["mean_len"]) / 2 for i in steps]) / 1000
    tok = [s[str(i)]["tok_s"] / v[str(i)]["tok_s"] for i in steps]
    d = res["dependence"]["tok_s_ratio_per_1k_tokens"]
    rho = res["dependence"]["tok_s_ratio_vs_mean_len"]["rho"]
    fig, ax = plt.subplots(figsize=(W * 0.8, 3.6))
    ax.axhline(1, color=MUTED, linewidth=1.1)
    xs = np.linspace(mean_len.min(), mean_len.max(), 2)
    ax.plot(xs, d["intercept"] + d["slope"] * xs, color=MUTED, linewidth=1.5)
    ax.plot(mean_len, tok, "o", color=S, mec="white", mew=0.8, ms=8)
    ax.text(0.03, 0.95, f"Spearman ρ = {rho:.2f}\n+{d['slope']:.2f}× per 1K tokens", transform=ax.transAxes, va="top", color=INK, fontsize=12.5)
    ax.set_xlabel("Mean response length at that step (K tokens)", color=INK)
    ax.set_ylabel("Rollout tokens/s,\nSparseSpec ÷ vLLM", color=INK)
    ps.style(ax, "both")
    ps.title(ax, "Each GRPO step (1–30)")
    ps.save(fig, "poster_rq3_length")


# ---------------------------------------------------------------- RQ4
def fig_rq4() -> None:
    rows = _load("rq4_summary")["rows"]
    comps = [("vLLM seed 1 (noise floor)", "vLLM seed 1, ckpt 0 (noise floor)", V),
             ("SparseSpec, step 0", "SparseSpec, ckpt 0", S), ("SparseSpec, step 50", "SparseSpec, ckpt 50", S),
             ("SparseSpec, step 100", "SparseSpec, ckpt 100", S)]
    metrics = [("accuracy", "Accuracy\n±2 points"), ("nll_per_token", "NLL per token\n±0.01 nats"),
               ("mean_len", "Mean length\n±500 tokens"), ("truncation", "Truncation\n±2 points")]
    fig, axes = plt.subplots(1, len(metrics), figsize=(W * 1.35, 3.6), sharey=True)
    for ax, (m, title) in zip(axes, metrics):
        ax.axvspan(-1, 1, color=ps.BAND, zorder=0)
        ax.axvline(0, color=MUTED, linewidth=1)
        for i, (label, key, col) in enumerate(comps):
            r = next(x for x in rows if x["comparison"] == key and x["metric"] == m)
            y = len(comps) - 1 - i
            lo, hi = (c / r["margin"] for c in r["ci"])
            ax.plot([lo, hi], [y, y], color=col, linewidth=3, solid_capstyle="round")
            ax.plot(r["diff"] / r["margin"], y, "o", color=col, ms=10, mfc=col if r["equivalent"] else "white", mew=2.2)
        ax.set_xlim(-1.45, 1.45)
        ax.set_xticks([-1, 0, 1])
        ax.set_title(title, fontsize=13.5, color=INK)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(MUTED)
        ax.tick_params(colors=MUTED, labelcolor=INK, left=False)
    axes[0].set_yticks(range(len(comps)), [c[0] for c in reversed(comps)])
    fig.supxlabel("Difference from vLLM seed 0 ÷ equivalence margin (bars: 90% CI; open marker: inconclusive)", fontsize=12.5, color=INK, y=0.02)
    fig.tight_layout()
    ps.save(fig, "poster_rq4")


def main():
    with ps.poster_rc():
        ends = fig_rollout()
        fig_sparsespec()
        fig_rq1()
        fig_rq2()
        fig_rq3()
        fig_rq4()
    print("rollout end times (s):", ends)
    print("wrote", sorted(p.name for p in (ROOT / "figures").glob("poster_*.png")))


if __name__ == "__main__":
    main()
