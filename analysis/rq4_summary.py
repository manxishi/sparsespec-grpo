"""RQ4 summary: every equivalence comparison on one scale.

Collects the analysis/out/rq4_<A>__<B>.json files written by analysis/rq4_equivalence.py and
plots each difference and its 90% CI as a fraction of its pre-registered margin, so the four
metrics share an axis: equivalence holds where the whole CI lies inside (-1, +1).
Also prints a secondary check for checkpoint-0 accuracy: SparseSpec against both vLLM seeds
pooled (16 samples per prompt).

    PYTHONPATH=. python analysis/rq4_summary.py     # after running rq4_equivalence.py on each pair
Writes analysis/out/rq4_summary.json and figures/rq4_equivalence.{pdf,png}.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt

from analysis import plotstyle as ps  # noqa: E402

from ssgrpo import stats as S  # noqa: E402
from ssgrpo.bench.jobs import read_jsonl_gz  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "analysis" / "out"
PAIRS = [  # (row label, file stem)
    ("vLLM seed 1, ckpt 0 (noise floor)", "rq4-vllm-seed0-step000__rq4-vllm-seed1-step000"),
    ("SparseSpec, ckpt 0", "rq4-vllm-seed0-step000__rq4-sparsespec-seed0-step000"),
    ("SparseSpec, ckpt 50", "rq4-vllm-seed0-step050__rq4-sparsespec-seed0-step050"),
    ("SparseSpec, ckpt 100", "rq4-vllm-seed0-step100__rq4-sparsespec-seed0-step100"),
]
METRICS = [("accuracy", "Accuracy (±0.02)"), ("nll_per_token", "NLL/token (±0.01)"),
           ("mean_len", "Mean length (±500 tok)"), ("truncation", "Truncation (±0.02)")]
# Colour = engine: the vLLM-vs-vLLM noise floor in vLLM blue, SparseSpec rows in orange.
COLORS = [ps.ARM["vLLM"], ps.ARM["SparseSpec"], ps.ARM["SparseSpec"], ps.ARM["SparseSpec"]]
MARKERS = ["o", "s", "D", "^"]
INK, MUTED = ps.INK, ps.MUTED


def pooled_check() -> dict:
    r = ROOT / "results"
    a = read_jsonl_gz(r / "rq4-vllm-seed0/samples/step000.jsonl.gz") + read_jsonl_gz(r / "rq4-vllm-seed1/samples/step000.jsonl.gz")
    b = read_jsonl_gz(r / "rq4-sparsespec-seed0/samples/step000.jsonl.gz")
    t = S.tost_paired(S.paired_diffs(S.per_prompt(b, "reward"), S.per_prompt(a, "reward")), 0.02)
    return {"what": "accuracy, SparseSpec ckpt 0 vs vLLM seeds 0+1 pooled (16/prompt)", **t.to_dict()}


def main():
    rows = []
    for name, stem in PAIRS:
        d = json.loads((OUT / f"rq4_{stem}.json").read_text())
        for m, _ in METRICS:
            r = d["results"][m]
            rows.append({"comparison": name, "metric": m, "diff": r["mean"], "ci": r["ci"], "margin": r["margin"],
                         "p": r["p"], "equivalent": r["equivalent"], "mde": r["mde"], "A": r["A"], "B": r["B"]})
    pooled = pooled_check()
    (OUT / "rq4_summary.json").write_text(json.dumps({"rows": rows, "pooled_ckpt0_accuracy": pooled}, indent=2))

    fig, axes = plt.subplots(1, len(METRICS), figsize=(10, 2.9), sharey=True)
    for ax, (m, title) in zip(axes, METRICS):
        ax.axvspan(-1, 1, color=ps.BAND, zorder=0)
        ax.axvline(0, color=MUTED, linewidth=0.8)
        for s in (-1, 1):
            ax.axvline(s, color=MUTED, linewidth=0.8, linestyle="--")
        for i, (name, _) in enumerate(PAIRS):
            r = next(x for x in rows if x["comparison"] == name and x["metric"] == m)
            y = len(PAIRS) - 1 - i
            lo, hi = (c / r["margin"] for c in r["ci"])
            ax.plot([lo, hi], [y, y], color=COLORS[i], linewidth=2)
            ax.plot(r["diff"] / r["margin"], y, marker=MARKERS[i], color=COLORS[i], markersize=7,
                    markerfacecolor=COLORS[i] if r["equivalent"] else "white", markeredgewidth=1.5)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xlim(-1.5, 1.5)
        ax.set_xlabel("Difference ÷ margin", fontsize=8, color=INK)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(MUTED)
        ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8, left=False)
    axes[0].set_yticks(range(len(PAIRS)), [n for n, _ in reversed(PAIRS)])
    fig.text(0.01, -0.04, "Bars: 90% CI of the paired difference (B − vLLM seed 0). Filled marker: equivalent (CI inside the margin); open: inconclusive.",
             fontsize=7.5, color=MUTED)
    fig.tight_layout()
    ps.save(fig, "rq4_equivalence")

    for r in rows:
        print(f"{r['comparison']:<36} {r['metric']:<14} diff {r['diff']:+9.4f}  CI [{r['ci'][0]:+9.4f}, {r['ci'][1]:+9.4f}]  "
              f"{'equivalent' if r['equivalent'] else 'inconclusive'}")
    print(f"pooled check: diff {pooled['mean']:+.4f} CI [{pooled['ci'][0]:+.4f}, {pooled['ci'][1]:+.4f}] equivalent {pooled['equivalent']}")


if __name__ == "__main__":
    main()
