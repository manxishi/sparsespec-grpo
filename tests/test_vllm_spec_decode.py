"""VLLMEngine's speculative-decoding bookkeeping, against a scripted stand-in for vLLM."""

import sys
import types
from types import SimpleNamespace as NS

import pytest

from ssgrpo.engine.vllm_engine import SpecDecodeCounter


def stats(accepted=None, drafted=None, k=2):
    """Scheduler stats for one step: every verified request drafts k tokens."""
    if drafted is None:
        return NS(spec_decoding_stats=None)
    per_pos = [min(accepted, drafted // k)] + [max(accepted - drafted // k, 0)] * (k - 1)
    return NS(spec_decoding_stats=NS(num_accepted_tokens=accepted, num_draft_tokens=drafted, num_drafts=drafted // k,
                                     num_accepted_tokens_per_pos=per_pos))


def test_counter_sums_until_taken_and_ignores_steps_without_spec_stats():
    c = SpecDecodeCounter()
    assert c.factory("vllm_config", 0) is c and c.take() == (0, 0)
    c.record(stats(3, 8), None)
    c.record(stats(), None, mm_cache_stats=None, engine_idx=0)
    c.record(None, None)
    c.record(stats(1, 2), None)
    c.log()
    c.log_engine_initialized()
    assert c.take() == (4, 10) and c.take() == (0, 0)
    assert c.totals == {"num_drafts": 5, "tokens_drafted": 10, "tokens_accepted": 4, "accepted_per_pos": [4, 0]}
    c.reset()
    assert c.totals == {"num_drafts": 0, "tokens_drafted": 0, "tokens_accepted": 0, "accepted_per_pos": []}


class FakeEngine:
    """Replays a script: each step is (tokens per request, stats or None)."""

    last = None
    with_logprobs, logprobs_per_step = False, None

    def __init__(self, args, stat_loggers):
        self.args, self.stat_loggers, self.script, self.requests = args, stat_loggers, [], []
        self.loggers = [f("vllm_config", 0) for f in stat_loggers or []]
        FakeEngine.last = self

    @classmethod
    def from_engine_args(cls, args, **kw):
        cls.call_kwargs = kw
        return cls(args, kw.get("stat_loggers"))

    def add_request(self, rid, prompt, params):
        self.requests.append(rid)

    def has_unfinished_requests(self):
        return bool(self.script)

    def get_num_unfinished_requests(self):
        return len(self.requests)

    def step(self):
        tokens, st = self.script.pop(0)
        if st is not None:
            for lg in self.loggers:
                lg.record(st, None, mm_cache_stats=None, engine_idx=0)
        last = not self.script
        lp = (lambda toks: [{t: NS(logprob=-0.5)} for t in toks][: self.logprobs_per_step]) if self.with_logprobs else (lambda toks: None)
        return [NS(request_id=rid, finished=last, outputs=[NS(token_ids=toks, logprobs=lp(toks), finish_reason="stop")])
                for rid, toks in zip(self.requests, tokens) if toks or last]


@pytest.fixture
def fake_vllm(monkeypatch):
    vllm = types.ModuleType("vllm")
    vllm.__version__ = "0.0.test"
    vllm.EngineArgs = lambda **kw: dict(kw)
    vllm.SamplingParams = lambda **kw: dict(kw)
    sp = types.ModuleType("vllm.sampling_params")
    sp.RequestOutputKind = NS(DELTA="delta")
    eng = types.ModuleType("vllm.v1.engine.llm_engine")
    eng.LLMEngine = FakeEngine
    for name, mod in {"vllm": vllm, "vllm.sampling_params": sp, "vllm.v1": types.ModuleType("vllm.v1"),
                      "vllm.v1.engine": types.ModuleType("vllm.v1.engine"), "vllm.v1.engine.llm_engine": eng}.items():
        monkeypatch.setitem(sys.modules, name, mod)
    FakeEngine.call_kwargs = None
    FakeEngine.with_logprobs, FakeEngine.logprobs_per_step = False, None
    from ssgrpo.engine.vllm_engine import VLLMEngine

    return VLLMEngine


def test_plain_engine_is_built_and_logged_exactly_as_before(fake_vllm):
    e = fake_vllm(max_num_seqs=2, return_logprobs=False)
    assert FakeEngine.call_kwargs == {} and "speculative_config" not in e.settings and "disable_log_stats" not in e.settings
    e.engine.script = [([[1], [2]], stats()), ([[3], []], None)]
    res = e.generate([[9]], n=2, temperature=1.0, max_tokens=4)
    assert [(g.tokens_emitted, g.tokens_accepted, g.tokens_drafted) for g in res.step_logs] == [(2, None, None), (1, None, None)]
    assert res.meta["engine"] == "vllm-0.0.test" and "speculative_config" not in res.meta and "spec_decode" not in res.meta
    assert [r.token_ids for r in res.rollouts] == [[1, 3], [2]]


def test_drafter_engine_logs_drafted_and_accepted_per_emitting_step(fake_vllm):
    cfg = {"method": "eagle3", "model": "some/drafter", "num_speculative_tokens": 2}
    e = fake_vllm(max_num_seqs=2, return_logprobs=False, speculative_config=cfg)
    assert FakeEngine.call_kwargs == {"stat_loggers": [e._spec.factory]}
    assert e.settings["speculative_config"] == cfg and e.settings["speculative_config"] is not cfg
    assert e.settings["disable_log_stats"] is False and e.engine.args["speculative_config"] == cfg
    e._spec.record(stats(5, 6), None)  # counted before the rollout (e.g. a scoring call): must not leak in
    e.engine.script = [
        ([[1], [2]], None),              # prefill step: one sampled token each, no drafts verified
        ([[3, 4, 5], [6]], stats(2, 4)), # two drafts each; request 0 keeps both, request 1 none
        ([[], []], stats(1, 2)),         # stats with no outputs roll into the next emitting step
        ([[7], [8, 9]], stats(1, 4)),
        ([[], []], stats(0, 2)),         # arrives after the last emitting step: added to the last line
    ]
    res = e.generate([[9]], n=2, temperature=1.0, max_tokens=8)
    assert [(g.tokens_emitted, g.tokens_accepted, g.tokens_drafted) for g in res.step_logs] == [(2, 0, 0), (4, 2, 4), (3, 2, 8)]
    assert sum(g.tokens_accepted for g in res.step_logs) == 4 and sum(g.tokens_drafted for g in res.step_logs) == 12
    assert res.meta["engine"] == "vllm-0.0.test+eagle3" and res.meta["speculative_config"] == cfg
    assert [r.token_ids for r in res.rollouts] == [[1, 3, 4, 5, 7], [2, 6, 8, 9]]
    assert e._spec.take() == (0, 0)
    # Rollout totals exclude what was counted before generate() and satisfy drafted == K * verifications.
    assert res.meta["spec_decode"] == {"num_drafts": 6, "tokens_drafted": 12, "tokens_accepted": 4, "accepted_per_pos": [4, 0]}


def test_empty_config_is_plain_and_stats_cannot_be_switched_off_with_a_drafter(fake_vllm):
    e = fake_vllm(speculative_config={})
    assert e._spec is None and FakeEngine.call_kwargs == {} and "speculative_config" not in e.settings
    with pytest.raises(ValueError):
        fake_vllm(speculative_config={"method": "eagle3"}, disable_log_stats=True)


def test_multi_token_steps_keep_one_logprob_per_token_or_fail_loudly(fake_vllm):
    FakeEngine.with_logprobs = True
    e = fake_vllm(max_num_seqs=1, speculative_config={"method": "eagle3"})
    e.engine.script = [([[1]], None), ([[2, 3, 4]], stats(2, 2))]
    res = e.generate([[9]], n=1, temperature=1.0, max_tokens=8)
    assert res.rollouts[0].token_ids == [1, 2, 3, 4] and res.rollouts[0].logprobs == [-0.5] * 4
    FakeEngine.logprobs_per_step = 1  # an engine that returned one logprob for a three-token step
    e = fake_vllm(max_num_seqs=1, speculative_config={"method": "eagle3"})
    e.engine.script = [([[1]], None), ([[2, 3, 4]], stats(2, 2))]
    with pytest.raises(AssertionError, match="line up"):
        e.generate([[9]], n=1, temperature=1.0, max_tokens=8)
