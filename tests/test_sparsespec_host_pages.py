"""Host bookkeeping must preserve exact page order and allocator safety."""

import array
import random

import pytest

from ssgrpo.engine.sparsespec_memory import _CheckedHostPages


class UpstreamStack:
    def __init__(self, capacity=32):
        self._MAX_CPU_CAPACITY = capacity
        self._free_cpu = array.array("i", range(capacity))

    def alloc_page_cpu(self):
        assert self._free_cpu
        return self._free_cpu.pop()

    def free_page_cpu(self, idx):
        assert idx not in self._free_cpu
        assert 0 <= idx < self._MAX_CPU_CAPACITY
        self._free_cpu.append(idx)


class CheckedStack(_CheckedHostPages, UpstreamStack):
    pass


def test_mixed_allocate_restore_matches_upstream_exactly():
    reference, checked = UpstreamStack(), CheckedStack()
    allocated = []
    rng = random.Random(731)
    for _ in range(2000):
        if reference._free_cpu and (not allocated or rng.random() < .55):
            expected = reference.alloc_page_cpu()
            assert checked.alloc_page_cpu() == expected
            allocated.append(expected)
        else:
            idx = allocated.pop(rng.randrange(len(allocated)))
            reference.free_page_cpu(idx)
            checked.free_page_cpu(idx)
        assert checked._free_cpu == reference._free_cpu
        assert list(checked._host_page_free) == [int(i in reference._free_cpu) for i in range(32)]


def test_double_free_invalid_id_and_exhaustion_leave_state_unchanged():
    pool = CheckedStack(2)
    with pytest.raises(RuntimeError, match="already restored"):
        pool.free_page_cpu(0)
    for idx in (-1, 2):
        with pytest.raises(RuntimeError, match="Invalid host page"):
            pool.free_page_cpu(idx)
    assert pool._free_cpu == array.array("i", [0, 1])
    assert pool.alloc_page_cpu() == 1
    assert pool.alloc_page_cpu() == 0
    with pytest.raises(RuntimeError, match="Out of host"):
        pool.alloc_page_cpu()
    pool.free_page_cpu(1)
    pool.free_page_cpu(0)
    assert pool.alloc_page_cpu() == 0


def test_fragmented_free_stack_reordering_preserves_flags_and_lifo():
    pool = CheckedStack(8)
    pool._free_cpu[-2], pool._free_cpu[-3] = pool._free_cpu[-3], pool._free_cpu[-2]
    assert [pool.alloc_page_cpu() for _ in range(3)] == [7, 5, 6]
    for idx in (6, 5, 7):
        pool.free_page_cpu(idx)
    assert list(pool._free_cpu) == [0, 1, 2, 3, 4, 6, 5, 7]
    assert all(pool._host_page_free)


def test_corrupt_stack_is_detected_before_allocation_mutates_it():
    pool = CheckedStack(2)
    pool._host_page_free[1] = 0
    with pytest.raises(RuntimeError, match="disagree"):
        pool.alloc_page_cpu()
    assert list(pool._free_cpu) == [0, 1]


def test_nonfresh_parent_pool_fails_instead_of_assuming_free_flags():
    class Nonfresh(UpstreamStack):
        def __init__(self):
            super().__init__()
            self._free_cpu.pop()

    class Invalid(_CheckedHostPages, Nonfresh):
        pass

    with pytest.raises(RuntimeError, match="fresh"):
        Invalid()
