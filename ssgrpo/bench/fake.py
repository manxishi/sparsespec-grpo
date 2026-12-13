"""A fake Engine for local tests of the harness (no GPU). Deterministic given ``seed``.

Each sequence gets a random length; generation is simulated one decode step at a time,
so the step logs have the same shape as a real engine's (active_seqs falls over time).
Tokens are drawn from a small alphabet that ``FakeTokenizer`` decodes; a sequence ends
with "</think> \\boxed{<answer>}" + EOS when it isn't truncated, so the reward path is exercised.
"""

from __future__ import annotations

import random

from ssgrpo.engine.interface import EngineStepLog, Rollout, RolloutResult

EOS = 0
_VOCAB = {EOS: "<|im_end|>", 1: " step", 2: " \\boxed{", 3: "}", 4: "</think>"}
_DIGIT0 = 10  # token 10+d decodes to str(d)


class FakeTokenizer:
    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        out = []
        for t in ids:
            if t == EOS and skip_special_tokens:
                continue
            out.append(str(t - _DIGIT0) if _DIGIT0 <= t < _DIGIT0 + 10 else _VOCAB.get(t, "?"))
        return "".join(out)

    @staticmethod
    def encode_answer(ans: str) -> list[int]:
        return [4, 2] + [_DIGIT0 + int(c) for c in ans] + [3]


class FakeEngine:
    name = "fake"
    version = "0"

    def __init__(self, seed: int = 0, max_len: int = 64, answer: str = "42", dt: float = 0.001, **kwargs):
        self.rng = random.Random(seed)
        self.max_len_default = max_len
        self.answer = answer
        self.dt = dt
        self.kwargs = kwargs
        self.t = 1_000_000.0  # fake clock, so tests don't sleep

    def generate(self, prompts, n, temperature, max_tokens):
        tail = FakeTokenizer.encode_answer(self.answer) + [EOS]
        lens = [self.rng.randint(len(tail), min(max_tokens, self.max_len_default) + 8) for _ in range(len(prompts) * n)]
        seqs = []
        for L in lens:
            if L > max_tokens:
                seqs.append(([1] * max_tokens, "length"))
            else:
                seqs.append(([1] * (L - len(tail)) + tail, "stop"))
        t_start = self.t
        logs, step = [], 0
        while True:
            active = sum(len(s) > step for s, _ in seqs)
            if not active:
                break
            self.t += self.dt
            logs.append(EngineStepLog(t=self.t, active_seqs=active, tokens_emitted=active))
            step += 1
        rollouts = [Rollout(token_ids=s, finish_reason=f, logprobs=[-0.5] * len(s)) for s, f in seqs]
        return RolloutResult(rollouts=rollouts, step_logs=logs, t_start=t_start, t_end=self.t + self.dt, meta={"engine": "fake-0"})

    def load_weights(self, path):
        return 0.0

    def score_responses(self, items):
        return [(-0.25 * len(r), len(r)) for _, r in items]

    def close(self):
        pass
