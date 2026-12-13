"""RQ4 power analysis: how many samples per prompt does the equivalence test need?

Inputs (all committed, no GPU):
  * results/baseline-vllm-seed0/metrics.jsonl: per-step reward mean and frac of all-equal
    groups at n=8, which pin down the spread of per-prompt accuracy;
  * results/baseline-vllm-seed0/drift/: 200 step-0 samples on the RQ4 held-out prompts
    (T=1, one per prompt): held-out accuracy, NLL/token and length spread.

Model: per-prompt accuracy p_i ~ Beta(a, b), fitted to (mean reward, P(all 8 equal)) from
training steps 1-10, then rescaled to the held-out mean. Two arms with the *same* sampling
distribution give a paired accuracy difference with Var(d_i) = 2 p_i (1 - p_i) / k.
NLL/length: within-prompt SD is bounded above by the across-sample SD of the drift samples
(which also contains between-prompt spread), so those MDEs are conservative.

    python analysis/rq4_power.py            # writes analysis/out/rq4_power.json, prints the table
"""

from __future__ import annotations

import json
import math
import statistics as st
from pathlib import Path

from scipy import optimize, special, stats as sps

from ssgrpo import results as R
from ssgrpo import stats as S

N_PROMPTS = 200
KS = (4, 8, 16)
ALPHA, POWER = 0.05, 0.8
OUT = Path(__file__).parent / "out" / "rq4_power.json"


def p_all_equal(a: float, b: float, n: int = 8) -> float:
    """P(all n Bernoulli(p) equal) for p ~ Beta(a, b) = E[p^n] + E[(1-p)^n]."""
    return math.exp(special.betaln(a + n, b) - special.betaln(a, b)) + math.exp(special.betaln(a, b + n) - special.betaln(a, b))


def fit_beta(mean: float, frac_eq: float) -> tuple[float, float]:
    def f(log_s):
        s = math.exp(log_s)
        return p_all_equal(mean * s, (1 - mean) * s) - frac_eq

    s = math.exp(optimize.brentq(f, math.log(1e-3), math.log(1e3)))
    return mean * s, (1 - mean) * s


def heldout_accuracy() -> float | None:
    try:
        from transformers import AutoTokenizer

        from ssgrpo import config as C
        from ssgrpo.data import load_rq4_heldout
        from ssgrpo.reward import score_batch
    except Exception:  # noqa: BLE001
        return None
    tok = AutoTokenizer.from_pretrained(C.MODEL_ID)
    gold = {d["id"]: d["answer"] for d in load_rq4_heldout()}
    s = R.read_jsonl(R.run_dir(R.BASELINE_RUN) / "drift" / "samples_step000.jsonl.gz")
    items = [(tok.decode(x["resp_ids"], skip_special_tokens=False), gold[x["id"]], x["finish_reason"]) for x in s]
    return st.mean(score_batch(items, workers=8))


def main() -> dict:
    m = [r for r in R.load_metrics(R.BASELINE_RUN) if r["step"] <= 10]
    tr_mean = st.mean(r["reward/mean"] for r in m)
    tr_eq = st.mean(r["reward/frac_groups_all_equal"] for r in m)
    a, b = fit_beta(tr_mean, tr_eq)
    acc = heldout_accuracy()
    target = acc if acc is not None else tr_mean
    # held-out: keep the fitted concentration, move the mean
    s = a + b
    ah, bh = target * s, (1 - target) * s
    # per-prompt p on a fine quantile grid (deterministic stand-in for 200 prompts)
    grid = [float(sps.beta.ppf((i + 0.5) / 2000, ah, bh)) for i in range(2000)]

    drift = json.loads((R.run_dir(R.BASELINE_RUN) / "drift" / "drift.json").read_text())["0"]
    nll = [-lp / n for lp, n in zip(drift["seq_logprob"], drift["seq_ntok"]) if n > 0]
    samples = R.read_jsonl(R.run_dir(R.BASELINE_RUN) / "drift" / "samples_step000.jsonl.gz")
    lens = [len(x["resp_ids"]) for x in samples]
    trunc = st.mean(x["finish_reason"] == "length" for x in samples)
    sd_nll, sd_len = st.stdev(nll), st.stdev(lens)

    table = {}
    for k in KS:
        sd_acc = S.accuracy_diff_sd(grid, k)
        sd_tr = math.sqrt(2 * trunc * (1 - trunc) / k)  # upper bound (truncation also clusters by prompt)
        table[k] = {
            "acc": {"sd_diff": sd_acc, "mde": S.mde(sd_acc, N_PROMPTS, ALPHA, POWER),
                    "power_at_2pt": S.tost_power(sd_acc, N_PROMPTS, 0.02, ALPHA), "power_at_3pt": S.tost_power(sd_acc, N_PROMPTS, 0.03, ALPHA)},
            "nll_per_token": {"sd_diff_upper": sd_nll * math.sqrt(2 / k), "mde_upper": S.mde(sd_nll * math.sqrt(2 / k), N_PROMPTS, ALPHA, POWER)},
            "mean_len": {"sd_diff_upper": sd_len * math.sqrt(2 / k), "mde_upper": S.mde(sd_len * math.sqrt(2 / k), N_PROMPTS, ALPHA, POWER)},
            "truncation": {"sd_diff_upper": sd_tr, "mde_upper": S.mde(sd_tr, N_PROMPTS, ALPHA, POWER)},
        }
    out = {
        "inputs": {"train_steps": "1-10", "train_reward_mean": tr_mean, "train_frac_groups_all_equal_n8": tr_eq,
                   "beta_fit_train": [a, b], "heldout_acc_step0_1sample": acc, "beta_heldout": [ah, bh],
                   "heldout_nll_per_token_mean": st.mean(nll), "heldout_nll_per_token_sd": sd_nll,
                   "heldout_len_mean": st.mean(lens), "heldout_len_sd": sd_len, "heldout_trunc_rate": trunc,
                   "n_prompts": N_PROMPTS, "alpha": ALPHA, "power": POWER},
        "by_samples_per_prompt": table,
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    o = main()
    print(json.dumps(o["inputs"], indent=2))
    print(f"\n{'k':>3} | {'acc MDE':>8} {'pow@2pt':>8} {'pow@3pt':>8} | {'NLL MDE≤':>9} | {'len MDE≤':>8} | {'trunc MDE≤':>10}")
    for k, t in o["by_samples_per_prompt"].items():
        print(f"{k:>3} | {t['acc']['mde']:8.4f} {t['acc']['power_at_2pt']:8.2f} {t['acc']['power_at_3pt']:8.2f} | "
              f"{t['nll_per_token']['mde_upper']:9.4f} | {t['mean_len']['mde_upper']:8.0f} | {t['truncation']['mde_upper']:10.4f}")
