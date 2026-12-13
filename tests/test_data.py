"""Phase 1 checks for the data loaders (downloads from HF)."""

import pytest

from ssgrpo import config as C
from ssgrpo.data import (
    filter_by_prompt_len,
    load_aime24,
    load_math500,
    load_math_train,
    load_rq4_heldout,
    norm_problem,
)

pytestmark = pytest.mark.slow


def test_math_train_counts():
    ex = load_math_train()
    # MATH train has 7,500 problems; levels 3-5 are about 75% of them.
    assert 5000 < len(ex) < 6000, len(ex)  # 5,584 as of Nov 2026
    assert {e["level"] for e in ex} == set(C.TRAIN_LEVELS)
    assert len({e["id"] for e in ex}) == len(ex)


def test_eval_counts():
    assert len(load_math500()) == 500
    assert len(load_aime24()) == 30


def test_rq4_heldout():
    h = load_rq4_heldout()
    assert len(h) == 200
    assert {e["level"] for e in h} <= set(C.TRAIN_LEVELS)
    m500 = {norm_problem(x["problem"]) for x in load_math500()}
    assert not any(norm_problem(e["problem"]) in m500 for e in h)
    assert all(e["id"].startswith("test/") for e in h)


def test_prompt_template_and_filter():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(C.MODEL_ID)
    ex = load_math_train()[:200]
    kept = filter_by_prompt_len(tok, ex)
    assert len(kept) >= 195
    text = tok.decode(kept[0]["prompt_ids"])
    assert text.startswith("<|im_start|>user\n")
    assert text.endswith("<|im_start|>assistant\n")  # thinking mode: model opens <think> itself
    assert C.PROMPT_SUFFIX.strip() in text
