"""Admission regressions without CUDA: real page counts and queue transitions."""

import array
from types import SimpleNamespace

import pytest

from ssgrpo.engine.sparsespec_memory import _BoundedAdmission, contiguous_pop_count


class Pool:
    page_size = 1

    def __init__(self, capacity=1024, host=1536):
        self.capacity = capacity
        self._MAX_CPU_CAPACITY = host
        self._free_gpu = set(range(capacity))
        self._free_cpu = array.array("i", range(host))

    @property
    def num_free_pages(self):
        return len(self._free_gpu)


class Cache:
    def __init__(self, pool, gpu=0, host=0):
        self.pool = pool
        self.indices = [pool._free_gpu.pop() for _ in range(gpu)]
        self.indices_cpu = [pool._free_cpu.pop() for _ in range(host)]
        self.moves = []

    def offload(self, count):
        self.indices_cpu.extend(self.pool._free_cpu.pop() for _ in range(count))
        cpu_range = self.indices_cpu[-count:][::-1]
        assert cpu_range == list(range(cpu_range[0], cpu_range[0] + count))
        for _ in range(count):
            self.pool._free_gpu.add(self.indices.pop())
        self.moves.append(("offload", count))

    def restore(self, count):
        cpu_range = self.indices_cpu[-count:][::-1]
        assert cpu_range == list(range(cpu_range[0], cpu_range[0] + count))
        self.indices.extend(self.pool._free_gpu.pop() for _ in range(count))
        self.pool._free_cpu.extend(self.indices_cpu.pop() for _ in range(count))
        self.moves.append(("restore", count))


class Request:
    MAX_OFFLOADING_LEN = 1024

    def __init__(self, pool, *, gpu=0, host=0, state="DRAFT", tokens=None, prompt=20, cap=30):
        self.kv_cache_ptr = Cache(pool, gpu, host)
        self.status = SimpleNamespace(name=state)
        self.len_input, self.len_output = prompt, cap
        self.token_ids = list(range(tokens if tokens is not None else gpu + host + 1))
        self.initial_idx = 3
        self.draft_probs = object()

    @property
    def len_kv_cache(self):
        return len(self.kv_cache_ptr.indices)

    @property
    def len_token_ids(self):
        return len(self.token_ids)

    def attach_kv_pool(self, pool):
        self.kv_cache_ptr = Cache(pool)


class Base:
    def __init__(self, pool, *, chunk_size=64):
        self.kv_pool = pool
        self.async_on = False
        self.admit_policy = "offloading"
        self.max_batch_size = 4
        self.active_requests, self.offload_requests = [], []
        self.prefilling_request = self.offloading_request = None
        self._args = {"chunk_size": chunk_size, "spec_stride": 8}

    def add_request(self, request, is_restore=False):
        assert not (is_restore and request.status.name == "NORMAL")
        self.active_requests.append(request)


class Scheduler(_BoundedAdmission, Base):
    reserve_full_cap = True  # the original policy; the tests below pin its behaviour


class OpenScheduler(_BoundedAdmission, Base):
    """The default policy: no full-cap reservation."""


def test_contiguous_transfer_runs_stop_before_gaps():
    assert contiguous_pop_count([0, 2, 3], 9, -1) == 2
    assert contiguous_pop_count([5, 4, 1], 9, 1) == 1
    assert contiguous_pop_count([5, 4, 3], 2, 1) == 2
    assert contiguous_pop_count([], 9, -1) == 0


def test_small_pool_restores_normal_prefill_using_logical_cached_length():
    pool = Pool()
    scheduler = Scheduler(pool)
    request = Request(pool, gpu=900, host=50, state="NORMAL", tokens=1000, prompt=1000, cap=1)
    scheduler.offload_requests = [request]
    scheduler.prefilling_request = request
    saved_tokens, saved_probs = request.token_ids[:], request.draft_probs
    scheduler.admit_requests([])
    assert scheduler.active_requests == [request]
    assert not scheduler.offload_requests
    assert request.len_kv_cache == 950
    assert request.initial_idx == 3 and request.draft_probs is saved_probs
    assert request.token_ids == saved_tokens
    assert scheduler.prefilling_request is request
    assert scheduler.admission_stats["normal_restores"] == 1
    assert scheduler.admission_stats["restore_pages"] == 50


def test_eviction_recomputes_demand_instead_of_parking_every_request():
    pool = Pool(64, 96)
    scheduler = Scheduler(pool)
    prefill = Request(pool, gpu=30, state="NORMAL", tokens=40, prompt=40, cap=1)
    decode = Request(pool, gpu=30)
    scheduler.active_requests = [prefill, decode]
    scheduler.prefilling_request = prefill
    scheduler.admit_requests([])
    assert scheduler.active_requests == [decode]
    assert scheduler.offload_requests == [prefill]
    assert scheduler.admission_stats["parked_requests"] == 1
    assert scheduler.admission_stats["offload_pages"] == 0  # Parking alone relieves demand.
    assert pool.num_free_pages >= scheduler._active_demand()


def test_partial_victim_is_drained_before_another_is_parked():
    pool = Pool(100, 150)
    scheduler = Scheduler(pool)
    parked = Request(pool, gpu=30, host=10)
    first = Request(pool, gpu=34)
    prefill = Request(pool, gpu=34, state="NORMAL", tokens=54, prompt=54, cap=1)
    scheduler.active_requests = [first, prefill]
    scheduler.offload_requests = [parked]
    scheduler.prefilling_request = prefill
    scheduler.admit_requests([])
    assert not parked.kv_cache_ptr.indices
    assert scheduler.offload_requests == [parked]
    assert scheduler.active_requests == [first, prefill]
    assert scheduler.admission_stats["offload_pages"] == 30
    assert scheduler.admission_stats["parked_requests"] == 0


def test_combined_reservations_delay_pending_work_without_allocating_it():
    pool = Pool(100, 150)
    scheduler = Scheduler(pool)
    first = Request(pool, gpu=10, cap=56)
    second = Request(pool, gpu=10, cap=56)
    pending = Request(pool, state="NORMAL", tokens=20, cap=56)
    scheduler.active_requests = [first, second]
    queue = [pending]
    scheduler.admit_requests(queue)
    assert queue == [pending] and pending.len_kv_cache == 0
    assert scheduler.admission_stats["peak_reserved_pages"] == 170
    assert len(scheduler.active_requests) == 2


def test_new_prefill_needs_only_next_chunk_but_reserves_complete_output():
    pool = Pool(100, 150)
    scheduler = Scheduler(pool, chunk_size=16)
    active = Request(pool, gpu=50)
    pending = Request(pool, state="NORMAL", tokens=60, prompt=60, cap=20)
    scheduler.active_requests = [active]
    queue = [pending]
    scheduler.admit_requests(queue)
    assert not queue and scheduler.active_requests == [active, pending]
    assert scheduler.prefilling_request is pending
    assert scheduler.admission_stats["peak_reserved_pages"] == 148


def test_host_clamp_and_zero_progress_error():
    pool = Pool(16, 1)
    scheduler = Scheduler(pool)
    request = Request(pool, gpu=10)
    scheduler._offload_chunk(request)
    assert request.kv_cache_ptr.moves == [("offload", 1)]
    with pytest.raises(RuntimeError, match="Offload cannot make progress.*free_host=0"):
        scheduler._offload_chunk(request)


def test_fragmented_cpu_stack_is_split_into_safe_copy_runs():
    pool = Pool(16, 4)
    scheduler = Scheduler(pool)
    request = Request(pool, gpu=3)
    pool._free_cpu = array.array("i", [0, 2, 3])
    scheduler._offload_chunk(request)
    scheduler._offload_chunk(request)
    assert request.kv_cache_ptr.moves == [("offload", 2), ("offload", 1)]
    scheduler._restore_all(request)
    assert request.kv_cache_ptr.moves[-2:] == [("restore", 1), ("restore", 2)]
    assert request.len_kv_cache == 3 and not request.kv_cache_ptr.indices_cpu


def test_multiple_stranded_gpu_fragments_fail_explicitly():
    pool = Pool(100, 150)
    scheduler = Scheduler(pool)
    scheduler.offload_requests = [Request(pool, gpu=20, host=20), Request(pool, gpu=20, host=20)]
    with pytest.raises(RuntimeError, match="Only the latest parked request"):
        scheduler.admit_requests([])


def test_empty_active_set_restores_latest_fragment_and_preserves_lifo():
    pool = Pool(100, 150)
    scheduler = Scheduler(pool)
    oldest = Request(pool, host=40)
    newest = Request(pool, gpu=30, host=20)
    scheduler.offload_requests = [oldest, newest]
    scheduler.admit_requests([])
    assert scheduler.active_requests == [newest]
    assert scheduler.offload_requests == [oldest]
    assert newest.len_kv_cache == 50 and not newest.kv_cache_ptr.indices_cpu


def test_duplicate_live_queue_entries_are_rejected():
    pool = Pool()
    scheduler = Scheduler(pool)
    request = Request(pool, gpu=20)
    scheduler.active_requests = [request]
    scheduler.offload_requests = [request]
    with pytest.raises(RuntimeError, match="appears twice"):
        scheduler.admit_requests([])


def test_repeated_growth_completion_restore_and_waiting_admission():
    pool = Pool(64, 96)
    scheduler = Scheduler(pool, chunk_size=8)
    waiting = [Request(pool, state="NORMAL", tokens=24, prompt=24, cap=24) for _ in range(4)]
    completed = []
    for _ in range(300):
        scheduler.admit_requests(waiting)
        for request in scheduler.active_requests[:]:
            needed = scheduler._needed(request)
            request.kv_cache_ptr.indices.extend(pool._free_gpu.pop() for _ in range(needed))
            if request.status.name != "NORMAL" or request.len_kv_cache == request.len_token_ids:
                request.token_ids.append(1)
                request.status.name = "DRAFT"
                if scheduler.prefilling_request is request:
                    scheduler.prefilling_request = None
            if request.len_token_ids - request.len_input == request.len_output:
                assert not request.kv_cache_ptr.indices_cpu
                pool._free_gpu.update(request.kv_cache_ptr.indices)
                request.kv_cache_ptr.indices.clear()
                scheduler.active_requests.remove(request)
                completed.append(request)
        if not waiting and not scheduler.active_requests and not scheduler.offload_requests:
            break
    assert len(completed) == len({id(request) for request in completed}) == 4
    assert pool.num_free_pages == pool.capacity and len(pool._free_cpu) == pool._MAX_CPU_CAPACITY
    assert scheduler.admission_stats["peak_live_requests"] == 2
    assert scheduler.admission_stats["offload_pages"] > 0
    assert scheduler.admission_stats["offload_pages"] == scheduler.admission_stats["restore_pages"]


# ---- default policy (no full-cap reservation) and asynchronous scheduling ----

def test_open_policy_admits_what_reservations_would_refuse():
    pool = Pool(100, 150)
    first, second = Request(pool, gpu=10, cap=56), Request(pool, gpu=10, cap=56)
    pending = Request(pool, state="NORMAL", tokens=20, cap=56)
    scheduler = OpenScheduler(pool)
    scheduler.active_requests = [first, second]
    queue = [pending]
    scheduler.admit_requests(queue)  # reserved pages 170+85 > 250 would block the old policy
    assert not queue and scheduler.active_requests == [first, second, pending]
    assert scheduler.admission_stats["reserve_full_cap"] is False
    assert scheduler.admission_stats["peak_resident_requests"] == 3


def test_open_policy_keeps_headroom_before_admitting_or_restoring():
    pool = Pool(1024, 1536)  # headroom = min(4096, 1024 // 8) = 128 pages
    scheduler = OpenScheduler(pool)
    busy = Request(pool, gpu=900)
    scheduler.active_requests = [busy]
    queue = [Request(pool, state="NORMAL", tokens=20, cap=56)]
    scheduler.admit_requests(queue)  # 124 free - 1 needed < 20 + 128
    assert len(queue) == 1 and scheduler.active_requests == [busy]
    parked = Request(pool, host=10)
    scheduler.offload_requests = [parked]
    scheduler.admit_requests(queue)  # 10 + 1 + 128 > 123: stays parked
    assert scheduler.offload_requests == [parked] and parked.kv_cache_ptr.indices_cpu
    # With nothing running, headroom must not stall the queue.
    scheduler.active_requests = []
    scheduler.admit_requests(queue)
    assert scheduler.active_requests == [parked] and not scheduler.offload_requests


def test_open_policy_fails_clearly_when_gpu_and_host_are_both_full():
    pool = Pool(16, 0)
    scheduler = OpenScheduler(pool)
    scheduler.active_requests = [Request(pool, gpu=8), Request(pool, gpu=8)]
    with pytest.raises(RuntimeError, match="GPU and host KV are both full"):
        scheduler.admit_requests([])


class AsyncScheduler(OpenScheduler):
    def __init__(self, pool, **kwargs):
        self.waits = 0
        super().__init__(pool, **kwargs)
        self.async_on = True

    def _quiesce(self):
        assert self.async_on
        self.waits += 1


def test_async_waits_for_the_gpu_before_moving_pages_and_never_parks_stall():
    pool = Pool(64, 96)
    scheduler = AsyncScheduler(pool)
    stalled = Request(pool, gpu=2, state="STALL")  # shortest, but its verification is in flight
    drafting, victim = Request(pool, gpu=40, state="DRAFT"), Request(pool, gpu=4, state="DRAFT")
    scheduler.active_requests = [stalled, drafting, victim]
    assert scheduler._needed(stalled) == 0
    pool._free_gpu.clear()  # two pages short
    scheduler.admit_requests([])
    assert scheduler.offload_requests == [victim] and scheduler.active_requests == [stalled, drafting]
    assert victim.kv_cache_ptr.moves == [("offload", 4)] and scheduler.waits == 1
    scheduler.active_requests = []
    pool._free_gpu.update(range(1000, 1042))  # the other two requests finished
    scheduler.admit_requests([])  # restore also waits first
    assert scheduler.active_requests == [victim] and scheduler.waits == 2


def test_stall_is_rejected_outside_async_and_only_stall_left_is_an_error():
    pool = Pool(64, 96)
    scheduler = OpenScheduler(pool)
    with pytest.raises(RuntimeError, match="Unexpected request state STALL"):
        scheduler._needed(Request(pool, gpu=1, state="STALL"))
    asynchronous = AsyncScheduler(pool)
    asynchronous.active_requests = [Request(pool, gpu=10, state="STALL"), Request(pool, state="NORMAL", tokens=80, prompt=80)]
    pool._free_gpu.clear()
    with pytest.raises(RuntimeError, match="No resident request can relieve GPU pressure"):
        asynchronous.admit_requests([])


def test_verification_buffer_guard_counts_only_verifying_requests():
    class Guarded(OpenScheduler):
        prepared = 0

    class Parent:
        def prepare_forward_inputs(self):
            Guarded.prepared += 1
            return "inputs"

    pool = Pool(1024, 1536)
    pool.kv_cache_class = SimpleNamespace(MAX_TOTAL_VERIFY_KV_LEN=100)
    scheduler = type("S", (Guarded, Parent, Base), {})(pool)
    scheduler.active_requests = [Request(pool, gpu=60, state="VERIFY"), Request(pool, gpu=500, state="DRAFT"),
                                 Request(pool, gpu=30, state="VERIFY")]
    assert scheduler.prepare_forward_inputs() == "inputs"
    assert scheduler.admission_stats["peak_verify_kv"] == 92
    scheduler.active_requests.append(Request(pool, gpu=7, state="VERIFY"))
    with pytest.raises(RuntimeError, match="exceeds upstream's buffer"):
        scheduler.prepare_forward_inputs()
    assert Guarded.prepared == 1
    del pool.kv_cache_class  # full-cache pools have no verification buffer
    plain = type("S", (Guarded, Parent, Base), {})(pool)
    plain.active_requests = scheduler.active_requests
    assert plain.prepare_forward_inputs() == "inputs"


def test_all_stalled_iteration_refreshes_the_selection_index_table(monkeypatch):
    import sys

    class Parent:
        outputs = (None, None)

        def prepare_forward_inputs(self):
            return self.outputs

    sent = {}

    def frombuffer(buffer, dtype):
        return SimpleNamespace(to=lambda device: sent.update(indices=list(buffer), device=device) or "gpu-table")

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(frombuffer=frombuffer, int32="int32"))
    pool = Pool(64, 96)
    scheduler = type("S", (AsyncScheduler, Parent, Base), {})(pool)
    scheduler.model = SimpleNamespace(device="cuda:0")
    survivor = Request(pool, gpu=3, state="STALL")
    scheduler.active_requests = [survivor]
    scheduler.spec_cache_args = {"all_kv_indptr_cpu": [0, 5, 8], "all_kv_indices_gpu": "stale"}  # a finished request was first
    assert scheduler.prepare_forward_inputs() == (None, None)
    assert list(scheduler.spec_cache_args["all_kv_indptr_cpu"]) == [0, 3]
    assert scheduler.spec_cache_args["all_kv_indices_gpu"] == "gpu-table"
    assert sent == {"indices": survivor.kv_cache_ptr.indices, "device": "cuda:0"}
    # A normal iteration is left to upstream, which refreshes the table itself.
    Parent.outputs = ({"token_ids": [1]}, {})
    scheduler.spec_cache_args = {"all_kv_indptr_cpu": "upstream", "all_kv_indices_gpu": "upstream"}
    scheduler.prepare_forward_inputs()
    assert scheduler.spec_cache_args["all_kv_indptr_cpu"] == "upstream"
