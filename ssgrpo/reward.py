"""Binary math reward.

reward = 1 iff
  * the response finished on its own (finish_reason != "length"),
  * it contains a closing ``</think>``,
  * the text AFTER the last ``</think>`` contains a ``\\boxed{...}``, and
  * the content of the last such box is equivalent to the reference under math-verify.
Otherwise 0.

math-verify's timeouts use SIGALRM, which only works in a process's main thread.
For batch scoring use ``score_batch``, which runs a process pool (each worker is
its own main thread).
"""

from __future__ import annotations

import re
from concurrent.futures import ProcessPoolExecutor

from math_verify import parse, verify
from math_verify.parser import LatexExtractionConfig

THINK_CLOSE = "</think>"
_BOXED_RE = re.compile(r"\\(?:boxed|fbox)\s*\{")

_LATEX_CFG = [LatexExtractionConfig(boxed_match_priority=0)]


def last_boxed(text: str) -> str | None:
    """Content of the last ``\\boxed{...}`` in text, with nested braces handled."""
    matches = list(_BOXED_RE.finditer(text))
    for m in reversed(matches):
        depth, i = 1, m.end()
        while i < len(text) and depth:
            c = text[i]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
            i += 1
        if depth == 0:
            return text[m.end() : i - 1].strip()
    return None


def extract_final_answer(response: str) -> str | None:
    """Final boxed answer after the last </think>, or None."""
    idx = response.rfind(THINK_CLOSE)
    if idx < 0:
        return None
    return last_boxed(response[idx + len(THINK_CLOSE) :])


def answers_equivalent(pred: str, gold: str, timeout: int | None = 5) -> bool:
    if pred.strip() == gold.strip():
        return True
    try:
        g = parse(f"\\boxed{{{gold}}}", extraction_config=_LATEX_CFG, parsing_timeout=timeout)
        p = parse(f"\\boxed{{{pred}}}", extraction_config=_LATEX_CFG, parsing_timeout=timeout)
        if not g or not p:
            return False
        return bool(verify(g, p, timeout_seconds=timeout))
    except Exception:
        return False


def math_reward(response: str, gold: str, finish_reason: str = "stop", timeout: int | None = 5) -> float:
    if finish_reason == "length":
        return 0.0
    pred = extract_final_answer(response)
    if pred is None or pred == "":
        return 0.0
    return 1.0 if answers_equivalent(pred, gold, timeout=timeout) else 0.0


def _score_one(args: tuple[str, str, str]) -> float:
    return math_reward(*args)


def score_batch(items: list[tuple[str, str, str]], workers: int = 8) -> list[float]:
    """items: (response_text, gold_answer, finish_reason)."""
    if workers <= 1:
        return [_score_one(x) for x in items]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_score_one, items, chunksize=4))
