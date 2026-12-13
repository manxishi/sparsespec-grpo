"""Equivalence statistics for RQ4: TOST, power and minimum detectable effect.

All comparisons are **paired by prompt**. Both arms sample the same prompts, so a
per-prompt summary (mean accuracy, token-weighted NLL, mean length, truncation rate)
is computed per arm, and the test runs on the per-prompt differences. Pairing removes
the between-prompt variance (problem difficulty), which dominates otherwise.

    from ssgrpo import stats as S
    a = S.per_prompt(samples_vllm, "reward")      # {prompt_id: mean reward}
    b = S.per_prompt(samples_ss, "reward")
    r = S.tost_paired(S.paired_diffs(b, a), margin=0.02)
    r.equivalent, r.ci, r.p

TOST (Schuirmann 1987): equivalence within ±margin is shown at level alpha iff both
one-sided t-tests reject, i.e. iff the (1 − 2·alpha) CI lies inside (−margin, +margin).
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Iterable


# ============================================================================ grouping
def per_prompt(samples: Iterable[dict], key: str, weight: str | None = None) -> dict[str, float]:
    """Mean of ``key`` per prompt id. With ``weight`` (e.g. "n_tokens"), the ratio
    sum(key) / sum(weight) per prompt, e.g. per_prompt(scores, "logprob_sum", "n_tokens")
    gives the token-weighted mean logprob per prompt."""
    num: dict[str, float] = defaultdict(float)
    den: dict[str, float] = defaultdict(float)
    for s in samples:
        v = s[key]
        v = float(v) if not isinstance(v, bool) else float(v)
        num[s["id"]] += v
        den[s["id"]] += float(s[weight]) if weight else 1.0
    return {k: num[k] / den[k] for k in num if den[k] > 0}


def paired_diffs(a: dict[str, float], b: dict[str, float]) -> list[float]:
    """a − b on the prompts both arms have (sorted by id). Raises if they share none."""
    ids = sorted(set(a) & set(b))
    if not ids:
        raise ValueError("no common prompts")
    return [a[i] - b[i] for i in ids]


# ============================================================================ TOST
@dataclass
class TOSTResult:
    n: int
    mean: float
    sd: float
    se: float
    df: int
    margin: float
    alpha: float
    ci: tuple[float, float]  # (1 - 2 alpha) CI of the mean difference
    p_lower: float  # H0: mean <= -margin
    p_upper: float  # H0: mean >= +margin
    p: float  # max of the two: equivalence p-value
    equivalent: bool
    mde: float  # smallest margin this sample could show at 80% power, given its sd (true diff 0)

    def to_dict(self) -> dict:
        return asdict(self)


def _t():
    from scipy import stats

    return stats.t


def tost_paired(diffs: list[float], margin: float, alpha: float = 0.05, power: float = 0.8) -> TOSTResult:
    """One-sample TOST on paired differences against ±margin."""
    n = len(diffs)
    assert n >= 2 and margin > 0
    m = sum(diffs) / n
    sd = math.sqrt(sum((d - m) ** 2 for d in diffs) / (n - 1))
    se = sd / math.sqrt(n)
    df = n - 1
    t = _t()
    if se == 0:
        inside = -margin < m < margin
        p_lo = p_hi = 0.0 if inside else 1.0
        ci = (m, m)
    else:
        p_lo = float(t.sf((m + margin) / se, df))  # reject mean <= -margin
        p_hi = float(t.cdf((m - margin) / se, df))  # reject mean >= +margin
        q = float(t.ppf(1 - alpha, df))
        ci = (m - q * se, m + q * se)
    p = max(p_lo, p_hi)
    return TOSTResult(n=n, mean=m, sd=sd, se=se, df=df, margin=margin, alpha=alpha, ci=ci, p_lower=p_lo, p_upper=p_hi,
                      p=p, equivalent=p < alpha, mde=mde(sd, n, alpha, power))


# ============================================================================ power / MDE
def mde(sd_diff: float, n: int, alpha: float = 0.05, power: float = 0.8) -> float:
    """Smallest equivalence margin TOST can establish with probability ``power`` when the true
    difference is 0: margin = (t_{1−α} + t_{1−β/2}) · sd/√n (Chow, Shao & Wang, §3.2)."""
    t = _t()
    df = n - 1
    beta = 1 - power
    return (float(t.ppf(1 - alpha, df)) + float(t.ppf(1 - beta / 2, df))) * sd_diff / math.sqrt(n)


def tost_power(sd_diff: float, n: int, margin: float, alpha: float = 0.05, true_diff: float = 0.0) -> float:
    """Approximate power of the paired TOST (shifted-t approximation, accurate for n ≳ 30)."""
    t = _t()
    df = n - 1
    se = sd_diff / math.sqrt(n)
    q = float(t.ppf(1 - alpha, df))
    # reject both sides iff -margin + q*se < mean_hat < margin - q*se
    hi = (margin - q * se - true_diff) / se
    lo = (-margin + q * se - true_diff) / se
    return max(0.0, float(t.cdf(hi, df) - t.cdf(lo, df)))


def accuracy_diff_sd(p_prompt: list[float], n_samples: int) -> float:
    """SD across prompts of the paired accuracy difference between two arms that sample from the
    *same* distribution, n_samples per prompt each: Var(d_i) = 2·p_i(1−p_i)/n_samples.
    The sd of d_i over prompts is sqrt(mean_i Var(d_i)) (the d_i have mean 0)."""
    v = [2 * p * (1 - p) / n_samples for p in p_prompt]
    return math.sqrt(sum(v) / len(v))


def required_samples(p_prompt: list[float], margin: float, alpha: float = 0.05, power: float = 0.8,
                     choices: Iterable[int] = (4, 8, 16, 32)) -> dict[int, dict]:
    """For each samples-per-prompt choice: sd of the paired accuracy difference, MDE and power at ``margin``."""
    n = len(p_prompt)
    out = {}
    for k in choices:
        sd = accuracy_diff_sd(p_prompt, k)
        out[k] = {"sd_diff": sd, "mde": mde(sd, n, alpha, power), "power_at_margin": tost_power(sd, n, margin, alpha)}
    return out
