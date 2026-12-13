"""RQ1 at the training configuration: SparseSpec vs vLLM on real GRPO batches.

Four training batches (steps 1, 26, 51, 76; checkpoints 0, 25, 50, 75), 16 prompts x 8 samples,
16K cap, 128 engine slots. Arms:
  vLLM in-loop          baseline engine logs (results/baseline-vllm-seed0/), the RQ3 reference
  vLLM harness          C's standalone rerun of step 1 (results/rq1-vllm/), token-identical to in-loop
  SparseSpec            B's runs (results/rq1-sparsespec/)
  SparseSpec, no spec.  B's speculation-off runs, kv_cache="full" (results/rq1-sparsespec-full/)

The arms draw different samples (SparseSpec is not seed-reproducible), so rollout-time ratios mix
engine speed with length differences; tokens/s ratios correct for that. The harness ran about 3%
faster than in-loop on the identical step-1 batch, so ratios against in-loop are slightly flattering
to the harness-run arms.

    PYTHONPATH=. python analysis/rq1_training.py
Writes analysis/out/rq1_training.json and figures/rq1_training.{pdf,png}.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from analysis import plotstyle as ps

ROOT = Path(__file__).resolve().parent.parent
STEPS = (1, 26, 51, 76)
HARNESS_RUNS = {"vLLM harness": "rq1-vllm", "SparseSpec": "rq1-sparsespec", "SparseSpec, no spec.": "rq1-sparsespec-full"}
INK, MUTED = ps.INK, ps.MUTED


def _row(wall, full, tail, tokens, full_tok_s, tail_tok_s, mean_len, reward):
    return {"wall_s": wall, "full_s": full, "tail_s": tail, "tokens": tokens, "tok_s": tokens / wall,
            "full_tok_s": full_tok_s, "tail_tok_s": tail_tok_s, "mean_len": mean_len, "reward": reward}


def load() -> dict[str, dict[int, dict]]:
    base = json.loads((ROOT / "analysis" / "out" / "rq1_baseline_phases.json").read_text())["per_step"]
    metrics = {}
    for line in (ROOT / "results" / "baseline-vllm-seed0" / "metrics.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            metrics[r["step"]] = r
    out = {"vLLM in-loop": {}}
    for r in base:
        if r["step"] in STEPS:
            tok = r["full_tokens"] + r["tail_tokens"]
            m = metrics.get(r["step"], {})
            out["vLLM in-loop"][r["step"]] = _row(r["wall_s"], r["full_s"], r["tail_s"], tok, r["full_tok_s"], r["tail_tok_s"],
                                                  m.get("len/mean"), m.get("reward/mean"))
    for arm, run in HARNESS_RUNS.items():
        p = ROOT / "results" / run / "meta.json"
        if not p.exists():
            continue
        out[arm] = {}
        for lab in json.loads(p.read_text())["labels"].values():
            step = lab["spec"]["log_step"]
            if step not in STEPS:
                continue
            s = lab["summary"]
            out[arm][step] = _row(s["time/rollout_s"], s["time/rollout_full_batch_s"], s["time/rollout_tail_s"], s["tokens_total"],
                                  s["rollout/full_batch_tokens_per_s"], s["rollout/tail_tokens_per_s"], s["len/mean"], s["reward/mean"])
    ref = out["vLLM in-loop"]
    for arm in [a for a in out if a != "vLLM in-loop"]:
        for step, v in out[arm].items():
            b = ref[step]
            v["vs_inloop"] = {"time": b["wall_s"] / v["wall_s"], "tok_s": v["tok_s"] / b["tok_s"],
                              "full_tok_s": v["full_tok_s"] / b["full_tok_s"], "tail_tok_s": v["tail_tok_s"] / b["tail_tok_s"]}
    if "vLLM harness" in out and 1 in out["vLLM harness"]:
        h = out["vLLM harness"][1]
        for arm in ("SparseSpec", "SparseSpec, no spec."):
            v = out.get(arm, {}).get(1)
            if v:
                v["vs_harness"] = {"time": h["wall_s"] / v["wall_s"], "tok_s": v["tok_s"] / h["tok_s"],
                                   "full_tok_s": v["full_tok_s"] / h["full_tok_s"], "tail_tok_s": v["tail_tok_s"] / h["tail_tok_s"]}
    return out


def summary(data: dict) -> dict:
    out = {}
    for arm in ("SparseSpec", "SparseSpec, no spec."):
        rows = [data[arm][s]["vs_inloop"] for s in STEPS if s in data.get(arm, {})]
        if rows:
            out[arm] = {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}
            tot = lambda a, k: sum(data[a][s][k] for s in STEPS)  # noqa: E731
            out[arm]["pooled_time"] = tot("vLLM in-loop", "wall_s") / tot(arm, "wall_s")
            out[arm]["pooled_tok_s"] = (tot(arm, "tokens") / tot(arm, "wall_s")) / (tot("vLLM in-loop", "tokens") / tot("vLLM in-loop", "wall_s"))
    return out


def figure(data: dict) -> None:
    """Rollout time per training batch by phase. Colour = engine (in-loop vLLM is the reference);
    light tint = tail phase."""
    arms = [a for a in ("vLLM in-loop", "SparseSpec, no spec.", "SparseSpec") if a in data]
    color = {"vLLM in-loop": "vLLM", "SparseSpec, no spec.": "SparseSpec, no spec.", "SparseSpec": "SparseSpec"}
    fig, ax = plt.subplots(figsize=(7, 3.4))
    w = 0.8 / len(arms)
    for j, arm in enumerate(arms):
        full_c, tail_c = ps.phase_colors(color[arm])
        xs = [i + (j - (len(arms) - 1) / 2) * w for i in range(len(STEPS))]
        full = [data[arm][s]["full_s"] for s in STEPS]
        tail = [data[arm][s]["tail_s"] for s in STEPS]
        ax.bar(xs, full, width=w * 0.92, color=full_c)
        ax.bar(xs, tail, width=w * 0.92, bottom=full, color=tail_c)
    ax.set_xticks(range(len(STEPS)), [f"Step {s}" for s in STEPS])
    ax.set_ylabel("Rollout time (s)", color=INK)
    ps.style(ax, labelsize=9)
    handles = [Patch(facecolor=ps.ARM[color[a]], label=a.replace("vLLM in-loop", "vLLM (in-loop)")) for a in arms]
    handles += [Patch(facecolor="#9a9994", label="Full batch (solid)"), Patch(facecolor="#d6d5d0", label="Tail (light)")]
    ax.legend(handles=handles, frameon=False, fontsize=8, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    ax.set_ylim(0, 1.15 * max(data[a][s]["wall_s"] for a in arms for s in STEPS))
    fig.tight_layout()
    ps.save(fig, "rq1_training")


def main():
    data = load()
    summ = summary(data)
    out = ROOT / "analysis" / "out" / "rq1_training.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"per_step": {a: {str(k): v for k, v in d.items()} for a, d in data.items()}, "summary": summ}, indent=2))
    figure(data)
    for arm, d in data.items():
        print(arm)
        for s, v in sorted(d.items()):
            r = v.get("vs_inloop")
            extra = f"  vs in-loop: time x{r['time']:.2f}, tok/s x{r['tok_s']:.2f} (full x{r['full_tok_s']:.2f}, tail x{r['tail_tok_s']:.2f})" if r else ""
            print(f"  step {s:3d}  wall {v['wall_s']:6.1f}s  full {v['full_s']:6.1f}s  tail {v['tail_s']:5.1f}s  {v['tok_s']:5.0f} tok/s  len {v['mean_len']:6.0f}{extra}")
    print("mean over 4 batches (vs in-loop):", json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
