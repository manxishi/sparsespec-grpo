"""Figures drawn for the final report (not included in this repo), written to figures/.

Figures drawn from committed analysis/out/*.json only (no GPU runs):
  report_speed       tokens/s relative to vLLM over the batch-size sweep: SparseSpec at three
                     length caps, speculation off, EAGLE-3 (16K cap)
  report_acceptance  draft acceptance across checkpoints and by position, SparseSpec vs EAGLE-3
  report_kv_share    analysis/rq1_kv_share.py's figure, redrawn with the rerun (RERUN_CELL below)

The report's other figures are figures/poster_sparsespec and figures/rq3_per_step.

Colours: analysis/plotstyle.py (vLLM blue, SparseSpec orange, speculation off aqua). EAGLE-3
is violet (#6a4ce2, slot 7 of the dataviz reference palette); it never shares a plot with
vLLM blue, which appears only as the grey reference line at 1.0. Orange/aqua/violet pass the
dataviz validator all-pairs in light mode; aqua is below 3:1 contrast, so lines are labelled.

    PYTHONPATH=. python analysis/report_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest import mock

import matplotlib.pyplot as plt
import numpy as np

from analysis import plotstyle as ps
from analysis import rq1_kv_share as kv

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "analysis" / "out"
FIG = ROOT / "figures"

S, OFF, E = ps.SPARSESPEC, ps.SPEC_OFF, "#6a4ce2"
INK, MUTED = ps.INK, ps.MUTED
W = 7.0


# SparseSpec's sweep run at 128 sequences and the 16K cap stalled once for 13.4 s (engine glitch,
# cause not found). The team agreed to use its identical-settings rerun instead in every plot and
# result: the RQ1 run on the step-1 batch (same 16 prompts x 8, checkpoint 0, seed, cap), whose
# tokens/s is divided by the same vLLM sweep run as the other cells. About 1.30 instead of 1.23.
RERUN_CELL = "bs128-cap16k"


def _load(name: str):
    return json.loads((OUT / f"{name}.json").read_text())


def _sparsespec_rerun_ratio() -> float:
    sweep = _load("rq1_sweep")
    rerun = _load("rq1_training")["per_step"]["SparseSpec"]["1"]["tok_s"]
    return rerun / sweep["vLLM"][RERUN_CELL]["tok_s"]


def _ref(ax):
    ax.axhline(1.0, color=MUTED, linewidth=1.2, linestyle="--", zorder=1)


def fig_speed() -> None:
    """Like the poster's RQ1 figure, plus EAGLE-3 (run at the 16K cap only)."""
    sweep = _load("rq1_sweep")
    e3 = _load("rq2_eagle3")
    bss = [32, 64, 128, 256]
    x = np.arange(len(bss))
    fig, ax = plt.subplots(figsize=(W * 0.8, 3.1))
    off = np.array([[sweep["SparseSpec, no spec."][f"bs{b}-cap{c}k"]["tokps_ratio"] for c in (4, 8, 16)]
                    for b in bss])
    ax.fill_between(x, off.min(1), off.max(1), color=ps.tint(OFF, 0.6), linewidth=0, zorder=1)
    ax.annotate("Spec. off (all caps)", (x[-1], off[-1].min()), xytext=(8, -1), textcoords="offset points",
                va="top", color=INK, fontsize=11)
    ax.hlines(1.0, -0.2, x[-1], color=MUTED, linewidth=1.2, linestyle="--", zorder=1)  # stops before the labels
    ax.annotate("vLLM", (x[-1], 1.0), xytext=(8, 0), textcoords="offset points", va="center",
                color=MUTED, fontsize=11)
    ea = [e3["sweep_16k"][f"bs{b}-cap16k"]["eagle3_tokps_ratio"] for b in bss]
    ax.plot(x, ea, marker="s", color=E, zorder=3)
    ax.annotate("EAGLE-3, 16K", (x[-1], ea[-1]), xytext=(8, 0), textcoords="offset points",
                va="center", color=INK, fontsize=11)
    for cap, ls, mk in ((16, "-", "o"), (8, "--", "s"), (4, ":", "D")):
        ys = [sweep["SparseSpec"][f"bs{b}-cap{cap}k"]["tokps_ratio"] for b in bss]
        if cap == 16:
            ys[bss.index(128)] = _sparsespec_rerun_ratio()
        ax.plot(x, ys, color=S, linestyle=ls, marker=mk, mfc=S if cap == 16 else "white", mew=1.6, zorder=3)
        ax.annotate(f"SparseSpec, {cap}K", (x[-1], ys[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", color=INK, fontsize=11)
    ax.set_xticks(x, [str(b) for b in bss])
    ax.set_xlim(-0.2, 4.35)
    ax.set_ylim(0.65, 1.85)
    ax.set_xlabel("Sequences per rollout (batch size)")
    ax.set_ylabel("Tokens/s relative to vLLM")
    ps.style(ax)
    fig.tight_layout()
    ps.save(fig, "report_speed", FIG)


def fig_kv_share() -> None:
    """analysis/rq1_kv_share.py's figure, with the rerun in place of the stalled SparseSpec cell."""
    cells = kv.analyse()
    next(c for c in cells if c["cell"] == RERUN_CELL)["sparsespec_tokps_ratio"] = _sparsespec_rerun_ratio()
    save = ps.save
    with mock.patch.object(kv.ps, "save", lambda fig, name, out_dir=None: save(fig, "report_kv_share", FIG)):
        kv.figure(cells)
    print("Spearman with the rerun:", kv.correlations(cells))


def fig_acceptance() -> None:
    sp_sets = [r for r in _load("rq2_acceptance") if r["temperature"] == 1.0 and r["run"].startswith("rq4")]
    sp_sets.sort(key=lambda r: r["checkpoint"])
    e3 = _load("rq2_eagle3")
    e_sets = sorted(e3["acceptance_sets"], key=lambda r: r["checkpoint"])

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(W, 2.9), gridspec_kw={"width_ratios": [1, 1.5]})
    ck = [r["checkpoint"] for r in sp_sets]
    a1.plot(ck, [r["phases"]["all"]["acceptance"] for r in sp_sets], "o-", color=S, label="SparseSpec")
    a1.plot([r["checkpoint"] for r in e_sets], [r["acceptance"] for r in e_sets], "s-", color=E,
            label="EAGLE-3")
    a1.set_xticks([0, 50, 100])
    a1.set_xlabel("Checkpoint (GRPO step)")
    a1.set_ylabel("Draft acceptance")
    a1.set_ylim(0.3, 1.02)
    a1.legend(frameon=False, loc="lower left", fontsize=10.5, bbox_to_anchor=(0, 0.25))
    ps.style(a1)
    ps.title(a1, "(a) Across training")

    # by position: the four RQ1 training batches, both drafters
    tb = _load("rq2_training_batches")
    per = e3["training_batches"]["per_step"]["EAGLE-3"]

    def pooled(rows_list):
        bins = [(b["from"], b["to"]) for b in rows_list[0]]
        acc = []
        for i in range(len(bins)):
            a = sum(r[i]["accepted"] for r in rows_list if i < len(r))
            d = sum(r[i]["drafted"] for r in rows_list if i < len(r))
            acc.append(a / d if d else np.nan)
        mids = [(lo + hi) / 2 for lo, hi in bins]
        return np.array(mids), np.array(acc)

    sx, sy = pooled([r["by_position"] for r in tb])
    ex, ey = pooled([per[s]["acceptance"]["by_position"] for s in ["1", "26", "51", "76"]])
    a2.plot(sx, sy, "o-", color=S, label="SparseSpec")
    a2.plot(ex, ey, "s-", color=E, label="EAGLE-3")
    a2.set_xscale("log")
    a2.set_xticks([100, 1000, 10000], ["100", "1K", "10K"])
    a2.set_xlabel("Tokens into the response")
    a2.set_ylim(0.3, 1.02)
    a2.annotate("SparseSpec", (sx[2], sy[2]), xytext=(8, 6), textcoords="offset points", color=INK, fontsize=11)
    a2.annotate("EAGLE-3", (ex[-1], ey[-1]), xytext=(-8, 10), textcoords="offset points", ha="right",
                color=INK, fontsize=11)
    ps.style(a2)
    ps.title(a2, "(b) By position (training batches)")
    fig.tight_layout()
    ps.save(fig, "report_acceptance", FIG)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    with ps.poster_rc():
        fig_speed()
        fig_acceptance()
    fig_kv_share()
    print("wrote", sorted(p.name for p in FIG.glob("report_*.pdf")))


if __name__ == "__main__":
    main()
