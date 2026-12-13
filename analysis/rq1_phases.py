"""RQ1 baseline phase analysis: where does vLLM rollout time go?

Reads the 100 in-loop engine logs of results/baseline-vllm-seed0/ (128 sequences per step)
and splits every rollout into the full-batch and tail phases with the shared
``phase_split`` (tail = fewer than TAIL_ACTIVE_FRACTION x 128 = 32 sequences active).

    PYTHONPATH=. python analysis/rq1_phases.py
Writes analysis/out/rq1_baseline_phases.json and figures/rq1_{phase_split,tokps_by_phase,active_seqs}.{pdf,png}.
"""

from __future__ import annotations

import json
import statistics as st
from pathlib import Path

import matplotlib.pyplot as plt

from analysis import plotstyle as ps  # noqa: E402
from ssgrpo import config as C  # noqa: E402
from ssgrpo import results as R  # noqa: E402
from ssgrpo.engine.interface import phase_split  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "analysis" / "out" / "rq1_baseline_phases.json"
FIG = ROOT / "figures"
TOTAL = C.ROLLOUTS_PER_STEP

# Shared style (analysis/plotstyle.py): colour = engine, so everything here is vLLM blue;
# the tail phase is a light tint (bars) or a dashed line.
BLUE, BLUE_TAIL = ps.phase_colors("vLLM")
INK, MUTED = ps.INK, ps.MUTED
style, save = ps.style, ps.save


def per_step() -> list[dict]:
    metrics = {r["step"]: r for r in R.load_metrics(R.BASELINE_RUN)}
    rows = []
    for step in R.engine_log_steps(R.BASELINE_RUN):
        logs, t0 = R.load_engine_log(R.BASELINE_RUN, step)
        ps = phase_split(logs, t0, TOTAL, C.TAIL_ACTIVE_FRACTION)
        wall = logs[-1].t - t0
        m = metrics.get(step, {})
        rows.append({
            "step": step,
            **ps,
            "wall_s": wall,
            "tail_frac_time": ps["tail_s"] / wall,
            "tail_frac_tokens": ps["tail_tokens"] / (ps["full_tokens"] + ps["tail_tokens"]),
            "full_tok_s": ps["full_tokens"] / ps["full_s"],
            "tail_tok_s": ps["tail_tokens"] / ps["tail_s"] if ps["tail_s"] else 0.0,
            "tail_ms_per_step": 1000 * ps["tail_s"] / ps["tail_steps"] if ps["tail_steps"] else 0.0,
            "full_ms_per_step": 1000 * ps["full_s"] / ps["full_steps"],
            # consistency with what the loop logged (time/rollout_s also covers the final engine bookkeeping)
            "metrics_full_s": m.get("time/rollout_full_batch_s"),
            "metrics_tail_s": m.get("time/rollout_tail_s"),
        })
    return rows


def blocks(rows, size=10):
    out = []
    for a in range(0, len(rows), size):
        b = rows[a : a + size]
        out.append({"steps": f"{b[0]['step']}-{b[-1]['step']}", **{k: st.mean(r[k] for r in b) for k in
                    ("wall_s", "full_s", "tail_s", "tail_frac_time", "tail_frac_tokens", "full_tok_s", "tail_tok_s", "full_ms_per_step", "tail_ms_per_step")}})
    return out


def fig_phase_split(rows):
    steps = [r["step"] for r in rows]
    full = [r["full_s"] for r in rows]
    tail = [r["tail_s"] for r in rows]
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    ax.bar(steps, full, width=0.8, color=BLUE, label="Full batch (≥ 32 active)")
    ax.bar(steps, tail, width=0.8, bottom=full, color=BLUE_TAIL, label="Tail (< 32 active)")
    ax.set_xlabel("GRPO step", color=INK)
    ax.set_ylabel("Rollout time (s)", color=INK)
    ax.set_xlim(0, len(rows) + 1)
    style(ax)
    ax.set_ylim(0, 1.2 * max(f + t for f, t in zip(full, tail)))
    ax.legend(frameon=False, fontsize=9, loc="upper left", ncol=2)
    ax.set_title("vLLM rollout time per step, split by phase", loc="left", fontsize=11, color=INK)
    save(fig, "rq1_phase_split")


def fig_tokps(rows):
    steps = [r["step"] for r in rows]
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    ax.plot(steps, [r["full_tok_s"] for r in rows], color=BLUE, linewidth=2)
    ax.plot(steps, [r["tail_tok_s"] for r in rows], color=BLUE, linewidth=2, linestyle="--")
    ax.text(steps[-1] + 1, rows[-1]["full_tok_s"], "Full batch", color=INK, fontsize=9, va="center")
    ax.text(steps[-1] + 1, rows[-1]["tail_tok_s"], "Tail", color=INK, fontsize=9, va="center")
    ax.set_xlabel("GRPO step", color=INK)
    ax.set_ylabel("Decode throughput (tokens/s)", color=INK)
    ax.set_ylim(0, None)
    ax.set_xlim(0, len(rows) + 12)
    style(ax)
    ax.set_title("Throughput collapses in the tail", loc="left", fontsize=11, color=INK)
    save(fig, "rq1_tokps_by_phase")


def fig_active(steps=(1, 50, 100)):
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    for step, ls in zip(steps, ("-", "--", ":")):
        logs, t0 = R.load_engine_log(R.BASELINE_RUN, step)
        ax.plot([lg.t - t0 for lg in logs], [lg.active_seqs for lg in logs], color=BLUE, linestyle=ls, linewidth=2, label=f"Step {step}")
    ax.axhline(C.TAIL_ACTIVE_FRACTION * TOTAL, color=MUTED, linestyle="--", linewidth=1)
    ax.text(2, C.TAIL_ACTIVE_FRACTION * TOTAL + 3, "tail threshold (32)", color=MUTED, fontsize=8)
    ax.set_xlabel("Time since rollout start (s)", color=INK)
    ax.set_ylabel("Active sequences", color=INK)
    ax.set_ylim(0, TOTAL + 5)
    style(ax)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("Active sequences within a rollout", loc="left", fontsize=11, color=INK)
    save(fig, "rq1_active_seqs")


def main():
    rows = per_step()
    summ = {
        "n_steps": len(rows),
        "mean": {k: st.mean(r[k] for r in rows) for k in ("wall_s", "full_s", "tail_s", "tail_frac_time", "tail_frac_tokens", "full_tok_s", "tail_tok_s", "full_ms_per_step", "tail_ms_per_step")},
        "max_tail_frac_time": max(rows, key=lambda r: r["tail_frac_time"])["tail_frac_time"],
        "max_abs_diff_vs_metrics_s": max(abs(r["full_s"] - r["metrics_full_s"]) + abs(r["tail_s"] - r["metrics_tail_s"]) for r in rows if r["metrics_full_s"] is not None),
        "blocks_of_10": blocks(rows),
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps({"summary": summ, "per_step": rows}, indent=2))
    fig_phase_split(rows)
    fig_tokps(rows)
    fig_active()
    return summ


if __name__ == "__main__":
    s = main()
    print(json.dumps({k: v for k, v in s.items() if k != "blocks_of_10"}, indent=2))
    print(f"{'steps':>7} {'wall':>6} {'full':>6} {'tail':>6} {'tail%t':>6} {'tail%tok':>8} {'full t/s':>8} {'tail t/s':>8} {'tail ms':>7}")
    for b in s["blocks_of_10"]:
        print(f"{b['steps']:>7} {b['wall_s']:6.0f} {b['full_s']:6.0f} {b['tail_s']:6.0f} {100*b['tail_frac_time']:6.1f} {100*b['tail_frac_tokens']:8.1f} {b['full_tok_s']:8.0f} {b['tail_tok_s']:8.0f} {b['tail_ms_per_step']:7.1f}")
