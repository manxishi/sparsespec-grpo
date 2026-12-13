"""RQ1 mechanism check: why SparseSpec's speedup grows with batch size and length.

SparseSpec drafts with sparse attention (about 5% of the KV cache) and verifies with one
full-attention pass, so it saves KV-cache reads but pays extra weight passes. If that is why it
speeds up more at large batch x long context, its speedup should track how much of plain vLLM's
decode time goes to reading the KV cache. This script measures that share from vLLM's own sweep
logs (results/rq1-sweep-vllm/); no new GPU runs.

Per sweep cell, from the engine logs (one line per decode step) and the samples' lengths:
  kv_tokens(step) = P * active + generated so far - tokens of finished sequences
    (all sequences start together and the shortest finish first; P = PROMPT_TOKENS per sequence)
  step time = fixed + c * kv_tokens    (least squares; top 1% of step times dropped as stalls)
  attention share = c * sum(kv_tokens) / total fitted time
Sanity check: c should be near KV_BYTES_PER_TOKEN / H100 bandwidth, about 34 ns per token.

Limits: vLLM's breakdown only, not SparseSpec's; a correlation across 12 cells, not an ablation;
the KV size is reconstructed, not logged (sensitivity to P is in the output).

    PYTHONPATH=. python analysis/rq1_kv_share.py
Writes analysis/out/rq1_kv_share.json and figures/rq1_kv_share.{pdf,png}.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

from analysis import plotstyle as ps

ROOT = Path(__file__).resolve().parent.parent
VLLM_RUN = ROOT / "results" / "rq1-sweep-vllm"
SWEEP_JSON = ROOT / "analysis" / "out" / "rq1_sweep.json"  # from analysis/rq1_sweep.py
OUT = ROOT / "analysis" / "out" / "rq1_kv_share.json"
BS, CAPS = (32, 64, 128, 256), (4, 8, 16)
PROMPT_TOKENS = 250  # approximate; small next to thousands of generated tokens
# Qwen3-1.7B, bf16: 2 (K and V) x 28 layers x 8 KV heads x 128 head dim x 2 bytes
KV_BYTES_PER_TOKEN = 2 * 28 * 8 * 128 * 2
H100_BANDWIDTH = 3.35e12  # bytes/s, HBM3


def kv_tokens(lengths: list[int], active: np.ndarray, emitted: np.ndarray, prompt_tokens: int) -> np.ndarray:
    """Tokens resident in the KV cache after each logged step."""
    lens = np.sort(np.asarray(lengths))
    shortest_cum = np.concatenate([[0], np.cumsum(lens)])
    finished = np.clip(len(lens) - active, 0, len(lens))
    return prompt_tokens * active + np.cumsum(emitted) - shortest_cum[finished]


def fit_step_time(dt: np.ndarray, kv: np.ndarray) -> dict:
    """Fit dt = fixed + c * kv on decode steps; returns the fit and the attention share."""
    m = (dt > 0) & (dt < np.percentile(dt, 99))
    X = np.c_[np.ones(m.sum()), kv[m]]
    (fixed, c), *_ = np.linalg.lstsq(X, dt[m], rcond=None)
    resid = dt[m] - X @ [fixed, c]
    attn = c * kv[m].sum()
    return {"steps": int(m.sum()), "fixed_ms": fixed * 1e3, "ns_per_kv_token": c * 1e9,
            "attn_ms_per_step": c * kv[m].mean() * 1e3, "attention_share": attn / (fixed * m.sum() + attn),
            "mean_kv_tokens": float(kv[m].mean()), "r2": 1 - (resid ** 2).sum() / ((dt[m] - dt[m].mean()) ** 2).sum()}


def load_cell(label: str):
    rows = lambda p: [json.loads(l) for l in gzip.open(p, "rt")]  # noqa: E731
    lens = [r["n_tokens"] for r in rows(VLLM_RUN / "samples" / f"{label}.jsonl.gz")]
    logs = rows(VLLM_RUN / "engine_logs" / f"{label}.jsonl.gz")
    t = np.array([r["t"] for r in logs])
    active = np.array([r["active_seqs"] for r in logs])
    emitted = np.array([r["tokens_emitted"] for r in logs])
    return lens, t, active, emitted


def analyse(prompt_tokens: int = PROMPT_TOKENS) -> list[dict]:
    sweep = json.loads(SWEEP_JSON.read_text())
    cells = []
    for bs in BS:
        for cap in CAPS:
            label = f"bs{bs}-cap{cap}k"
            lens, t, active, emitted = load_cell(label)
            kv = kv_tokens(lens, active, emitted, prompt_tokens)
            fit = fit_step_time(np.diff(t), kv[1:])
            ssp = sweep.get("SparseSpec", {}).get(label, {})
            cells.append({"cell": label, "bs": bs, "cap_k": cap, **fit,
                          "sparsespec_tokps_ratio": ssp.get("tokps_ratio")})
    return cells


def correlations(cells: list[dict]) -> dict:
    ok = [c for c in cells if c["sparsespec_tokps_ratio"]]
    y = [c["sparsespec_tokps_ratio"] for c in ok]
    return {k: float(spearmanr([c[k] for c in ok], y)[0]) for k in ("mean_kv_tokens", "attention_share")}


def figure(cells: list[dict]) -> None:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1.35, 1]})
    # left: vLLM's time per decode step, split into fixed cost and KV-cache (attention) cost
    x, ticks, labels = 0.0, [], []
    for cap in CAPS:
        for bs in BS:
            c = next(c for c in cells if c["bs"] == bs and c["cap_k"] == cap)
            a1.bar(x, c["fixed_ms"], color=ps.MUTED, width=0.8, label="Fixed: weights + overhead" if x == 0 else None)
            a1.bar(x, c["attn_ms_per_step"], bottom=c["fixed_ms"], color=ps.VLLM, width=0.8,
                   label="KV-cache reads (attention)" if x == 0 else None)
            a1.text(x, c["fixed_ms"] + c["attn_ms_per_step"] + 0.3, f"{c['attention_share']:.0%}",
                    ha="center", fontsize=7, color=ps.INK)
            ticks.append(x); labels.append(str(bs)); x += 1
        a1.text(x - 2.5, -0.11, f"{cap}K cap", ha="center", va="top", fontsize=8.5, color=ps.MUTED,
                transform=a1.get_xaxis_transform())
        x += 0.8
    a1.set_xticks(ticks, labels, fontsize=8)
    a1.set_ylabel("vLLM ms per decode step (fitted)")
    a1.set_xlabel("batch size (sequences), grouped by length cap", labelpad=22)
    a1.set_ylim(0, 21)
    a1.legend(frameon=False, fontsize=8, loc="upper left", ncols=2)
    ps.title(a1, "Attention's share of vLLM's decode time grows with batch × length", fontsize=10)
    ps.style(a1, labelsize=8)
    # right: SparseSpec speedup against KV-cache size
    markers = {4: "s", 8: "^", 16: "o"}
    for cap in CAPS:
        cs = [c for c in cells if c["cap_k"] == cap and c["sparsespec_tokps_ratio"]]
        a2.plot([c["mean_kv_tokens"] / 1e3 for c in cs], [c["sparsespec_tokps_ratio"] for c in cs],
                marker=markers[cap], linestyle="none", color=ps.SPARSESPEC, markersize=7,
                mfc=ps.SPARSESPEC if cap == 16 else "white", mew=1.5, label=f"{cap}K cap")
    a2.axhline(1.0, color=ps.MUTED, linewidth=1, linestyle="--")
    a2.text(0.98, 1.01, "vLLM", color=ps.MUTED, fontsize=8, va="bottom", ha="right",
            transform=a2.get_yaxis_transform())
    a2.set_xscale("log")
    a2.set_xticks([50, 100, 200, 400], ["50", "100", "200", "400"])
    a2.xaxis.set_minor_formatter(plt.NullFormatter())
    a2.set_xlabel("average tokens in vLLM's KV cache (thousands, log scale)")
    a2.set_ylabel("SparseSpec tokens/s ÷ vLLM")
    rho = correlations(cells)["mean_kv_tokens"]
    a2.legend(frameon=False, fontsize=8, loc="upper left", title=f"Spearman ρ = {rho:.2f}", title_fontsize=8)
    ps.title(a2, "SparseSpec's speedup tracks KV-cache size", fontsize=10)
    ps.style(a2, grid_axis="both", labelsize=8)
    fig.tight_layout()
    ps.save(fig, "rq1_kv_share")


def main() -> None:
    cells = analyse()
    sens = {p: correlations(analyse(p)) for p in (150, 400)}
    out = {"cells": cells, "spearman_vs_sparsespec_ratio": correlations(cells),
           "spearman_prompt_token_sensitivity": {str(p): v for p, v in sens.items()},
           "theory_ns_per_kv_token": KV_BYTES_PER_TOKEN / H100_BANDWIDTH * 1e9,
           "assumptions": {"prompt_tokens": PROMPT_TOKENS, "kv_bytes_per_token": KV_BYTES_PER_TOKEN,
                           "h100_bandwidth_bytes_per_s": H100_BANDWIDTH}}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))
    figure(cells)
    for c in cells:
        print(f"{c['cell']:14} KV {c['mean_kv_tokens']/1e3:5.0f}K  fixed {c['fixed_ms']:.2f} ms  "
              f"{c['ns_per_kv_token']:.1f} ns/token  attention {c['attention_share']:.0%}  R2 {c['r2']:.2f}  "
              f"SparseSpec x{c['sparsespec_tokps_ratio']:.2f}")
    print("Spearman:", out["spearman_vs_sparsespec_ratio"], "sensitivity:", out["spearman_prompt_token_sensitivity"],
          f"theory {out['theory_ns_per_kv_token']:.1f} ns/token")


if __name__ == "__main__":
    main()
