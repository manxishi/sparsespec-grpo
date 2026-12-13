"""Contract bookkeeping independent of torch/CUDA or the upstream checkout."""

import array
import sys
import weakref
from types import SimpleNamespace

from ssgrpo.engine.sparsespec_engine import _TrackingScheduler, trim_response


class _Base:
    def __init__(self, **kwargs):
        self.async_on = False
        self.eos_token_id = [99, 100]


class Scheduler(_TrackingScheduler, _Base):
    pass


def request(tokens, state="NORMAL", cap=8, index=0):
    return SimpleNamespace(token_ids=array.array("i", tokens), len_input=2,
                           len_output=cap, status=SimpleNamespace(name=state), request_id=index)


def test_eos_included_and_cap_precedence():
    assert trim_response([1, 99, 3], 2, {99}) == ([1, 99], "stop")
    assert trim_response([1, 2, 99], 2, {99}) == ([1, 2], "length")
    assert trim_response([99, 100], 8, {99, 100}) == ([99], "stop")


def test_drafts_are_not_emitted_or_stopped_before_verification():
    s = Scheduler(num_requests=8)
    r = request([99, 100, 1])  # EOS in the prompt is irrelevant.
    assert not s.is_request_complete(r)
    r.status.name = "DRAFT"
    r.token_ids.extend([2, 99, 7])
    assert not s.is_request_complete(r)
    s.log_performance_metrics(0)
    assert s.logs[-1].tokens_emitted == 1
    assert s.logs[-1].active_seqs == 8  # Includes requests not admitted yet.
    r.status.name = "VERIFY"
    r.token_ids = array.array("i", [99, 100, 1, 3, 99, 7])
    s.log_throughput_metrics(3, 2, 3)
    assert s.is_request_complete(r)
    assert list(r.token_ids) == [99, 100, 1, 3, 99]
    assert r.finish_reason == "stop"
    assert s.is_request_complete(r)  # Repeated checks cannot emit/count twice.
    s.log_performance_metrics(0)
    assert s.logs[-1].tokens_emitted == 2
    assert s.logs[-1].tokens_accepted == 2
    assert s.logs[-1].tokens_drafted == 3
    assert s.logs[-1].active_seqs == 8
    s.log_performance_metrics(0)
    assert s.logs[-1].active_seqs == 7
    assert s.logs[-1].tokens_emitted == 0


def test_verification_overshoot_is_clipped_and_bonus_is_not_accepted_draft():
    s = Scheduler(num_requests=1)
    r = request([5, 6, 1], cap=3)
    assert not s.is_request_complete(r)
    r.status.name = "VERIFY"
    r.token_ids.extend([2, 3, 4, 5])
    s.log_throughput_metrics(3, 3, 4)
    assert s.is_request_complete(r)
    assert r.finish_reason == "length"
    assert list(r.token_ids) == [5, 6, 1, 2, 3]
    s.log_performance_metrics(0)
    assert s.logs[0].tokens_emitted == 3
    assert s.logs[0].tokens_accepted == 3
    assert s.logs[0].tokens_drafted == 3


def test_retired_cache_lives_until_selected_index_kernel_finishes(monkeypatch):
    events = []

    class Cache:
        pass

    cache = Cache()
    weak = weakref.ref(cache)
    req = SimpleNamespace(kv_cache_ptr=cache)
    del cache

    class RetiringBase(_Base):
        def update_requests(self):
            req.kv_cache_ptr = None
            assert weak() is not None  # Raw pointer is still used by the kernel.
            events.append("kernel_enqueued")
            return [req]

    def synchronize():
        assert weak() is not None
        events.append("kernel_finished")

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=SimpleNamespace(
        current_stream=lambda: SimpleNamespace(synchronize=synchronize))))
    s = type("Scheduler", (_TrackingScheduler, RetiringBase), {})(num_requests=1)
    s.active_requests = [req]
    s.update_requests()
    assert weak() is None
    assert events == ["kernel_enqueued", "kernel_finished"]


# ---- asynchronous scheduling: placeholders, delayed verification ----

class _AsyncBase(_Base):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.async_on = True


class AsyncScheduler(_TrackingScheduler, _AsyncBase):
    pass


def test_async_plain_decoding_commits_everything_but_the_placeholder():
    s = AsyncScheduler(num_requests=1)
    r = request([5, 6, -233])  # prompt [5, 6]; first sampled token still on the GPU
    assert not s.is_request_complete(r, -2)
    s.log_performance_metrics(0)
    assert s.logs[-1].tokens_emitted == 0
    r.token_ids = array.array("i", [5, 6, 7, -233])  # 7 copied back, next placeholder appended
    assert not s.is_request_complete(r, -2)
    r.token_ids = array.array("i", [5, 6, 7, 99, -233])  # EOS copied back one iteration late
    assert s.is_request_complete(r, -2)
    assert list(r.token_ids) == [5, 6, 7, 99] and r.finish_reason == "stop"
    s.log_performance_metrics(0)
    assert s.logs[-1].tokens_emitted == 2


def test_async_speculation_commits_only_when_the_stalled_verification_lands():
    s = AsyncScheduler(num_requests=1)
    r = request([5, 6, -233])
    assert not s.is_request_complete(r, -2)  # NORMAL: first token is a placeholder
    r.status.name = "DRAFT"
    r.token_ids = array.array("i", [5, 6, 1, 2, 3, -233])
    assert not s.is_request_complete(r, -2)
    r.status.name = "VERIFY"
    assert not s.is_request_complete(r, -2)  # result arrives next iteration
    s.log_performance_metrics(0)
    assert s.logs[-1].tokens_emitted == 0
    r.status.name = "STALL"
    r.token_ids = array.array("i", [5, 6, 1, 2, 99, 4])  # verified: accepted 2, EOS, bonus token after EOS
    s.log_throughput_metrics(3, 2, 3)
    assert s.is_request_complete(r, -2)
    assert list(r.token_ids) == [5, 6, 1, 2, 99] and r.finish_reason == "stop"
    s.log_performance_metrics(0)
    assert (s.logs[-1].tokens_emitted, s.logs[-1].tokens_accepted, s.logs[-1].tokens_drafted) == (3, 2, 3)


def test_async_rejects_unresolved_placeholders_and_wrong_check_index():
    import pytest

    s = AsyncScheduler(num_requests=1)
    stalled = request([5, 6, 1, -233, 3], state="STALL")
    with pytest.raises(RuntimeError, match="placeholder"):
        s.is_request_complete(stalled, -2)
    with pytest.raises(RuntimeError, match="check index"):
        s.is_request_complete(request([5, 6, 1]), -1)
    with pytest.raises(RuntimeError, match="check index"):
        Scheduler(num_requests=1).is_request_complete(request([5, 6, 1]), -2)
    with pytest.raises(RuntimeError, match="Unexpected request state"):
        Scheduler(num_requests=1).is_request_complete(request([5, 6, 1], state="STALL"))


def test_async_prepare_time_check_never_commits_a_filled_placeholder():
    # A plain-decoding request was parked; upstream filled its placeholder (here
    # with EOS) while it sat in the parked queue. Upstream's prepare-time assert
    # must see "not complete"; the token commits at the next update instead.
    s = AsyncScheduler(num_requests=1)
    r = request([5, 6, 7, -233])
    assert not s.is_request_complete(r, -2)  # commits 7
    r.token_ids = array.array("i", [5, 6, 7, 99])
    assert not s.is_request_complete(r, -2)
    s.log_performance_metrics(0)
    assert s.logs[-1].tokens_emitted == 1 and not s._finished
    r.token_ids.append(-233)  # the next update appends a new placeholder
    assert s.is_request_complete(r, -2)
    assert list(r.token_ids) == [5, 6, 7, 99] and r.finish_reason == "stop"
