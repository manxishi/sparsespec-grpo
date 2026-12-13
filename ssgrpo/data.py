"""Data loaders: MATH L3-5 train, MATH-500, AIME 2024, RQ4 held-out set.

Each example is a dict: {"id", "problem", "answer", "level", "subject"}.
``build_prompt`` turns one into chat-templated prompt token ids.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from ssgrpo import config as C
from ssgrpo.reward import last_boxed

REPO_ROOT = Path(__file__).resolve().parent.parent
RQ4_HELDOUT_PATH = REPO_ROOT / "data" / "rq4_heldout.jsonl"  # built locally, not committed
RQ4_HELDOUT_IDS_PATH = REPO_ROOT / "data" / "rq4_heldout_ids.json"  # committed: ids + sha256
RQ4_HELDOUT_KEYS = ("id", "problem", "answer", "level", "subject")

MATH_SUBJECTS = (
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
)


def norm_problem(text: str) -> str:
    return " ".join(text.split())


def _load_math_split(split: str, levels=C.TRAIN_LEVELS) -> list[dict]:
    from datasets import load_dataset

    out = []
    for subj in MATH_SUBJECTS:
        ds = load_dataset(C.TRAIN_DATASET, subj, split=split)
        for i, row in enumerate(ds):
            if row["level"] not in levels:
                continue
            ans = last_boxed(row["solution"])
            if ans is None:
                continue
            out.append(
                {
                    "id": f"{split}/{subj}/{i}",
                    "problem": row["problem"],
                    "answer": ans,
                    "solution": row["solution"],
                    "level": row["level"],
                    "subject": subj,
                }
            )
    return out


def load_math_train() -> list[dict]:
    """MATH train, levels 3-5, every subject; problems with an extractable boxed answer."""
    return _load_math_split("train")


def load_math500() -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset(C.MATH500_DATASET, split="test")
    return [
        {"id": r["unique_id"], "problem": r["problem"], "answer": r["answer"], "level": r["level"], "subject": r["subject"]}
        for r in ds
    ]


def load_aime24() -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset(C.AIME24_DATASET, split="train")
    return [{"id": f"aime24/{r['id']}", "problem": r["problem"], "answer": str(r["answer"]), "level": None, "subject": "aime"} for r in ds]


def make_rq4_heldout(n: int = 200, seed: int = 0) -> list[dict]:
    """200 MATH test problems, L3-5, excluding every MATH-500 problem."""
    m500 = {norm_problem(x["problem"]) for x in load_math500()}
    pool = [x for x in _load_math_split("test") if norm_problem(x["problem"]) not in m500]
    rng = random.Random(seed)
    rng.shuffle(pool)
    return sorted(pool[:n], key=lambda x: x["id"])


def build_rq4_heldout() -> Path:
    """Write data/rq4_heldout.jsonl from the committed ids and the public MATH test split.

    The problem texts are not redistributed in this repository, only their ids. This rebuilds the
    exact file the experiments used and fails if its sha256 differs from the committed one.
    """
    import hashlib

    spec = json.loads(RQ4_HELDOUT_IDS_PATH.read_text())
    by_id = {x["id"]: x for x in _load_math_split("test")}
    missing = [i for i in spec["ids"] if i not in by_id]
    if missing:
        raise RuntimeError(f"{len(missing)} held-out ids not found in {C.TRAIN_DATASET} (e.g. {missing[0]})")
    text = "".join(json.dumps({k: by_id[i][k] for k in RQ4_HELDOUT_KEYS}) + "\n" for i in spec["ids"])
    digest = hashlib.sha256(text.encode()).hexdigest()
    if digest != spec["sha256"]:
        raise RuntimeError(f"rebuilt held-out set has sha256 {digest}, expected {spec['sha256']}: "
                           "the public dataset may have changed")
    RQ4_HELDOUT_PATH.write_text(text)
    return RQ4_HELDOUT_PATH


def load_rq4_heldout() -> list[dict]:
    """The 200 held-out problems; builds data/rq4_heldout.jsonl on first use (needs network)."""
    if not RQ4_HELDOUT_PATH.exists():
        build_rq4_heldout()
    with open(RQ4_HELDOUT_PATH) as f:
        return [json.loads(line) for line in f]


def chat_messages(problem: str) -> list[dict]:
    return [{"role": "user", "content": problem + C.PROMPT_SUFFIX}]


def build_prompt_text(tokenizer, problem: str) -> str:
    return tokenizer.apply_chat_template(
        chat_messages(problem), tokenize=False, add_generation_prompt=True, enable_thinking=C.ENABLE_THINKING
    )


def build_prompt_ids(tokenizer, problem: str) -> list[int]:
    return tokenizer(build_prompt_text(tokenizer, problem), add_special_tokens=False)["input_ids"]


def filter_by_prompt_len(tokenizer, examples: list[dict], max_tokens: int = C.MAX_PROMPT_TOKENS) -> list[dict]:
    """Drop examples whose templated prompt exceeds max_tokens; attach prompt_ids."""
    out = []
    for ex in examples:
        ids = build_prompt_ids(tokenizer, ex["problem"])
        if len(ids) <= max_tokens:
            out.append({**ex, "prompt_ids": ids})
    return out


def train_order(examples: list[dict], seed: int = 0) -> list[dict]:
    """Deterministic shuffled order; the run consumes it sequentially (cursor = steps * prompts_per_step)."""
    ex = sorted(examples, key=lambda x: x["id"])
    random.Random(seed).shuffle(ex)
    return ex
