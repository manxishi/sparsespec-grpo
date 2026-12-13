"""Named prompt sets for the harness. Every arm resolves the same spec to the same token ids.

  "rq4"             all 200 RQ4 held-out prompts (data/rq4_heldout_ids.json)
  "rq4[a:b]"        a slice of them
  "train_step:N"    the N-th training batch of the baseline run: train_order(seed=0)[16(N-1):16N]
  "train[a:b]"      a slice of train_order(seed=0) (5,578 prompts after the length filter)

Items are dicts with ``id``, ``prompt_ids`` (ssgrpo.data.build_prompt_ids) and ``answer``.
"""

from __future__ import annotations

import re

from ssgrpo import config as C

_SLICE = re.compile(r"^(rq4|train)(?:\[(\d*):(\d*)\])?$")
_STEP = re.compile(r"^train_step:(\d+)$")


def parse(spec: str) -> tuple[str, int | None, int | None]:
    """-> (source, start, stop). Pure; tested."""
    m = _STEP.match(spec)
    if m:
        n = int(m.group(1))
        assert n >= 1, spec
        return "train", C.PROMPTS_PER_STEP * (n - 1), C.PROMPTS_PER_STEP * n
    m = _SLICE.match(spec)
    if not m:
        raise ValueError(f"bad prompt spec {spec!r}")
    a, b = m.group(2), m.group(3)
    return m.group(1), (int(a) if a else None), (int(b) if b else None)


def resolve(spec: str, tokenizer) -> list[dict]:
    from ssgrpo.data import build_prompt_ids, load_rq4_heldout

    src, a, b = parse(spec)
    if src == "rq4":
        data = load_rq4_heldout()[a:b]
        return [{"id": d["id"], "prompt_ids": build_prompt_ids(tokenizer, d["problem"]), "answer": d["answer"]} for d in data]
    from ssgrpo.grpo_loop import load_train_examples

    data = load_train_examples(tokenizer, seed=0)[a:b]
    return [{"id": d["id"], "prompt_ids": d["prompt_ids"], "answer": d["answer"]} for d in data]
