"""RQ4: are two engines' sample sets statistically equivalent?

Compares sample set B against reference A (paired by prompt) with the pre-registered
TOST margins (pre-registered 2026-11-28): accuracy ±0.02, NLL ±0.01 nats/token (common
vLLM scorer under the generating checkpoint), mean length ±500 tokens, truncation ±0.02.

    PYTHONPATH=. python analysis/rq4_equivalence.py A_RUN/LABEL B_RUN/LABEL [--root results] [--ckpt K]
    # e.g. noise floor:      rq4-vllm-seed0/step000 rq4-vllm-seed1/step000
    #      SparseSpec vs vLLM: rq4-vllm-seed0/step050 rq4-sparsespec-seed0/step050

Prints a table and writes analysis/out/rq4_<A>__<B>.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ssgrpo import stats as S
from ssgrpo.bench.jobs import load_meta, read_jsonl_gz

ROOT = Path(__file__).resolve().parent.parent
MARGINS = {"accuracy": 0.02, "nll_per_token": 0.01, "mean_len": 500.0, "truncation": 0.02}


def load(root: Path, ref: str, ckpt: int | None) -> dict:
    run, label = ref.split("/")
    d = root / run
    meta = load_meta(d)
    lab = meta["labels"][label]
    k = lab["spec"]["ckpt"] if ckpt is None else ckpt
    samples = read_jsonl_gz(d / "samples" / f"{label}.jsonl.gz")
    for s in samples:
        s["truncated"] = float(s["finish_reason"] == "length")
    sp = d / "scores" / f"{label}.ckpt{k:03d}.jsonl.gz"
    scores = read_jsonl_gz(sp) if sp.exists() else None
    return {"ref": ref, "meta": lab, "samples": samples, "scores": scores, "score_ckpt": k}


def compare(a: dict, b: dict) -> dict:
    if a["meta"]["prompts_sha"] != b["meta"]["prompts_sha"]:
        raise SystemExit("prompt sets differ (prompts_sha)")
    metrics = {
        "accuracy": (S.per_prompt(a["samples"], "reward"), S.per_prompt(b["samples"], "reward")),
        "mean_len": (S.per_prompt(a["samples"], "n_tokens"), S.per_prompt(b["samples"], "n_tokens")),
        "truncation": (S.per_prompt(a["samples"], "truncated"), S.per_prompt(b["samples"], "truncated")),
    }
    if a["scores"] and b["scores"]:
        nll = lambda sc: {k: -v for k, v in S.per_prompt(sc, "logprob_sum", "n_tokens").items()}  # noqa: E731
        metrics["nll_per_token"] = (nll(a["scores"]), nll(b["scores"]))
    out = {}
    for name, (pa, pb) in metrics.items():
        r = S.tost_paired(S.paired_diffs(pb, pa), MARGINS[name])
        mean = lambda d: sum(d.values()) / len(d)  # noqa: E731
        out[name] = {"A": mean(pa), "B": mean(pb), **r.to_dict()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--root", default=str(ROOT / "results"))
    ap.add_argument("--ckpt", type=int, help="score checkpoint (default: the generating checkpoint)")
    args = ap.parse_args()
    root = Path(args.root)
    a, b = load(root, args.a, args.ckpt), load(root, args.b, args.ckpt)
    res = compare(a, b)
    print(f"A = {args.a}   B = {args.b}   (B − A, paired by prompt, n = {next(iter(res.values()))['n']})")
    print(f"{'metric':<14} {'A':>9} {'B':>9} {'diff':>9} {'90% CI':>22} {'margin':>8} {'p':>7}  equivalent  MDE")
    for k, r in res.items():
        print(f"{k:<14} {r['A']:9.4f} {r['B']:9.4f} {r['mean']:9.4f} [{r['ci'][0]:9.4f}, {r['ci'][1]:9.4f}] {r['margin']:8.3f} {r['p']:7.4f}  "
              f"{'YES' if r['equivalent'] else 'no ':<10}  {r['mde']:.4f}")
    out = ROOT / "analysis" / "out" / f"rq4_{args.a.replace('/', '-')}__{args.b.replace('/', '-')}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"A": args.a, "B": args.b, "margins": MARGINS, "results": res}, indent=2))


if __name__ == "__main__":
    main()
