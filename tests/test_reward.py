"""Phase 1 checks for the reward function.

Run: pytest tests/ -q   (the gold-solution test downloads MATH from HF)
"""

import pytest

from ssgrpo.reward import extract_final_answer, last_boxed, math_reward, score_batch


def resp(think: str, answer: str) -> str:
    return f"<think>\n{think}\n</think>\n\n{answer}"


# --- equivalent forms score 1 ---------------------------------------------
@pytest.mark.parametrize(
    "pred,gold",
    [
        ("\\frac{1}{2}", "\\frac12"),
        ("\\dfrac{1}{2}", "\\frac{1}{2}"),
        ("0.5", "\\frac{1}{2}"),
        ("2\\sqrt{2}", "\\sqrt{8}"),
        ("x^2+2x+1", "(x+1)^2"),
        ("\\left( 3, \\frac{\\pi}{2} \\right)", "(3,\\frac{\\pi}{2})"),
        ("[2, 5)", "[2,5)"),
        ("10", "10"),
        ("10.0", "10"),
        ("1, 2, 3", "3, 2, 1"),
        ("\\text{(C)}", "\\text{(C)}"),
        ("-\\frac{3}{4}", "-0.75"),
        ("90^\\circ", "90"),
        ("\\$5", "5"),
    ],
)
def test_equivalent_forms(pred, gold):
    assert math_reward(resp("work", f"The answer is $\\boxed{{{pred}}}$."), gold) == 1.0


# --- wrong / malformed cases score 0 --------------------------------------
@pytest.mark.parametrize(
    "response,gold,finish",
    [
        (resp("work", "The answer is $\\boxed{3}$."), "4", "stop"),  # wrong answer
        (resp("work", "The answer is 4."), "4", "stop"),  # missing box
        (resp("work", "The answer is $\\boxed{}$."), "4", "stop"),  # empty box
        ("<think>\nlong reasoning ... \\boxed{4}", "4", "length"),  # truncated, no </think>
        (resp("work", "The answer is $\\boxed{4}$."), "4", "length"),  # truncated after answer
        ("The answer is $\\boxed{4}$.", "4", "stop"),  # no </think> at all
        (resp("so it is \\boxed{4}", "Final: 4"), "4", "stop"),  # box only inside thinking
        (resp("work", "$\\boxed{\\frac{1}{3}}$"), "\\frac{1}{2}", "stop"),
        (resp("work", "$\\boxed{x+1}$"), "x-1", "stop"),
    ],
)
def test_zero_cases(response, gold, finish):
    assert math_reward(response, gold, finish) == 0.0


def test_last_box_after_think_wins():
    r = resp("maybe \\boxed{3}", "First \\boxed{5}, corrected: \\boxed{4}")
    assert extract_final_answer(r) == "4"
    assert math_reward(r, "4") == 1.0


def test_nested_braces():
    assert last_boxed("x \\boxed{\\frac{a}{b^{2}}} y") == "\\frac{a}{b^{2}}"


def test_score_batch_matches_serial():
    items = [(resp("w", "\\boxed{4}"), "4", "stop"), (resp("w", "\\boxed{5}"), "4", "stop")] * 4
    assert score_batch(items, workers=2) == [1.0, 0.0] * 4


# --- gold solutions of 50 MATH train problems score 1 ---------------------
@pytest.mark.slow
def test_gold_solutions_score_one():
    from ssgrpo.data import load_math_train, train_order

    examples = train_order(load_math_train(), seed=123)[:50]
    items = [(resp("reasoning", ex["solution"]), ex["answer"], "stop") for ex in examples]
    scores = score_batch(items, workers=4)
    failures = [(ex["id"], ex["answer"]) for ex, s in zip(examples, scores) if s != 1.0]
    assert not failures, failures
