"""RQ1 step-0 sweep: batch size x length cap, full-batch vs tail time.

Reads results/rq1-sweep-vllm/, results/rq1-sweep-sparsespec/ (speculation on) and
results/rq1-sweep-sparsespec-full/ (B's speculation-off arm: the same engine with kv_cache="full")
and plots rollout time split by phase. Batch size = sequences (prompts train[:bs/8] x 8 samples).

Ratios are against vLLM, "x faster" (> 1 = SparseSpec faster):
  speedup_wall      vLLM rollout time / arm rollout time (the samples differ, so lengths differ too)
  tokps_ratio       arm tokens/s / vLLM tokens/s (whole rollout; corrects for different lengths)
  full_tokps_ratio  the same within the full-batch phase
  tail_tokps_ratio  the same within the tail phase; None if either arm has under MIN_TAIL_S of tail
  spec_gain         speculation on / off, tokens/s (SparseSpec only)

    PYTHONPATH=. python analysis/rq1_sweep.py
Writes analysis/out/rq1_sweep.json and figures/rq1_sweep.{pdf,png}, figures/rq1_sweep_ratio.{pdf,png}.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt

from analysis import plotstyle as ps

ROOT = Path(__file__).resolve().parent.parent
RUNS = {"vLLM": "rq1-sweep-vllm", "SparseSpec": "rq1-sweep-sparsespec", "SparseSpec, no spec.": "rq1-sweep-sparsespec-full"}
MIN_TAIL_S = 2.0  # below this a tail-phase rate is noise
BS, CAPS = (32, 64, 128, 256), (4, 8, 16)
INK, MUTED = ps.INK, ps.MUTED


def load() -> dict:
    out = {}
    for arm, run in RUNS.items():
        p = ROOT / "results" / run / "meta.json"
        if not p.exists():
            continue
        labels = json.loads(p.read_text())["labels"]
        out[arm] = {}
        for bs in BS:
            for cap in CAPS:
                lab = labels.get(f"bs{bs}-cap{cap}k")
                if lab:
                    s = lab["summary"]
                    out[arm][f"bs{bs}-cap{cap}k"] = {
                        "bs": bs, "cap_k": cap, "wall_s": s["time/rollout_s"], "full_s": s["time/rollout_full_batch_s"],
                        "tail_s": s["time/rollout_tail_s"], "tok_s": s["rollout/tokens_per_s"],
                        "full_tok_s": s["rollout/full_batch_tokens_per_s"], "tail_tok_s": s["rollout/tail_tokens_per_s"],
                        "truncation": s["len/truncation_rate"], "mean_len": s["len/mean"], "gpu_peak_gb": s.get("mem/gpu_peak_gb"),
                    }
    for arm in [a for a in out if a != "vLLM"]:
        for k, v in out[arm].items():
            b = out["vLLM"].get(k)
            if not b:
                continue
            v["speedup_wall"] = b["wall_s"] / v["wall_s"]
            v["tokps_ratio"] = v["tok_s"] / b["tok_s"]
            v["full_tokps_ratio"] = v["full_tok_s"] / b["full_tok_s"] if b["full_tok_s"] and v["full_tok_s"] else None
            tails = min(b["tail_s"], v["tail_s"]) >= MIN_TAIL_S
            v["tail_tokps_ratio"] = v["tail_tok_s"] / b["tail_tok_s"] if tails else None
    on, off = out.get("SparseSpec", {}), out.get("SparseSpec, no spec.", {})
    for k, v in on.items():
        if k in off:
            v["spec_gain"] = v["tok_s"] / off[k]["tok_s"]
    return out


def figure(data: dict) -> None:
    """Rollout time by phase, one panel per cap. Colour = engine; light tint = tail phase."""
    arms = list(data)
    fig, axes = plt.subplots(1, len(CAPS), figsize=(10, 3.4), sharey=False)
    for ax, cap in zip(axes, CAPS):
        w = 0.8 / len(arms)
        for j, arm in enumerate(arms):
            full_c, tail_c = ps.phase_colors(arm)
            xs, full, tail = [], [], []
            for i, bs in enumerate(BS):
                c = data[arm].get(f"bs{bs}-cap{cap}k")
                if c:
                    xs.append(i + (j - (len(arms) - 1) / 2) * w)
                    full.append(c["full_s"])
                    tail.append(c["tail_s"])
            ax.bar(xs, full, width=w * 0.92, color=full_c, label=f"{arm}: full batch" if cap == CAPS[0] else None)
            ax.bar(xs, tail, width=w * 0.92, bottom=full, color=tail_c, label=f"{arm}: tail" if cap == CAPS[0] else None)
        ax.set_xticks(range(len(BS)), [str(b) for b in BS])
        ps.title(ax, f"Length cap {cap}K", fontsize=10)
        ax.set_xlabel("Sequences per rollout", color=INK, fontsize=9)
        ps.style(ax, labelsize=8)
    axes[0].set_ylabel("Rollout time (s)", color=INK)
    fig.legend(frameon=False, fontsize=8, loc="upper center", ncol=len(arms), bbox_to_anchor=(0.5, 1.14))
    fig.tight_layout()
    ps.save(fig, "rq1_sweep")


def ratio_figure(data: dict) -> None:
    """Tokens/s relative to vLLM by batch size, one panel per cap: SparseSpec whole rollout,
    full-batch and tail phases, and the speculation-off engine (whole rollout)."""
    O, A = ps.ARM["SparseSpec"], ps.ARM["SparseSpec, no spec."]
    series = [("SparseSpec", "tokps_ratio", O, "-", "o", O, "SparseSpec, whole rollout"),
              ("SparseSpec", "full_tokps_ratio", O, ":", "s", O, "SparseSpec, full-batch phase"),
              ("SparseSpec", "tail_tokps_ratio", O, "--", "D", "white", "SparseSpec, tail phase"),
              ("SparseSpec, no spec.", "tokps_ratio", A, "-", "^", A, "Speculation off, whole rollout")]
    fig, axes = plt.subplots(1, len(CAPS), figsize=(10, 3.4), sharey=True)
    for ax, cap in zip(axes, CAPS):
        ax.axhline(1.0, color=MUTED, linewidth=1)
        for arm, key, col, ls, mk, mfc, name in series:
            xs, ys = [], []
            for i, bs in enumerate(BS):
                c = data.get(arm, {}).get(f"bs{bs}-cap{cap}k")
                if c and c.get(key) is not None:
                    xs.append(i)
                    ys.append(c[key])
            ax.plot(xs, ys, color=col, linestyle=ls, marker=mk, markersize=5, mfc=mfc, mew=1.4, linewidth=2,
                    label=name if cap == CAPS[0] else None)
        ax.set_xticks(range(len(BS)), [str(b) for b in BS])
        ps.title(ax, f"Length cap {cap}K", fontsize=10)
        ax.set_xlabel("Sequences per rollout", color=INK, fontsize=9)
        ps.style(ax, labelsize=8)
    axes[0].set_ylabel("Tokens/s relative to vLLM", color=INK)
    fig.legend(frameon=False, fontsize=8, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.1))
    fig.tight_layout()
    ps.save(fig, "rq1_sweep_ratio")


def main():
    data = load()
    out = ROOT / "analysis" / "out" / "rq1_sweep.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(data, indent=2))
    figure(data)
    if len(data) > 1:
        ratio_figure(data)
    f = lambda x: "  -  " if x is None else f"{x:5.2f}"  # noqa: E731
    for arm, cells in data.items():
        print(arm)
        for k, c in cells.items():
            extra = (f"  time x{c['speedup_wall']:.2f}  tok/s x{c['tokps_ratio']:.2f} (full {f(c['full_tokps_ratio'])}, tail {f(c['tail_tokps_ratio'])})"
                     + (f"  spec on/off {c['spec_gain']:.2f}" if "spec_gain" in c else "")) if "speedup_wall" in c else ""
            print(f"  {k:14} wall {c['wall_s']:6.1f}s  full {c['full_s']:6.1f}s  tail {c['tail_s']:6.1f}s  {c['tok_s']:6.0f} tok/s  trunc {c['truncation']:.2f}{extra}")


if __name__ == "__main__":
    main()
