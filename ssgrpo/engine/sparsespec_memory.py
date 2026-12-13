"""Bounded synchronous admission; no GPU imports, so invariants are testable."""

from __future__ import annotations


class _CheckedHostPages:
    """Preserve the upstream LIFO page stack, with O(1) double-free checks.

    One byte per host page replaces an array membership scan on every restore.
    Only alloc_page_cpu/free_page_cpu may add/remove stack entries. Reordering
    free entries (used by the fragmented-transfer smoke) preserves these flags.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        capacity = self._MAX_CPU_CAPACITY
        if len(self._free_cpu) != capacity or any(page != i for i, page in enumerate(self._free_cpu)):
            raise RuntimeError("Expected a fresh, ordered host page pool")
        self._host_page_free = bytearray([1]) * capacity

    def alloc_page_cpu(self):
        if not self._free_cpu:
            raise RuntimeError("Out of host KV pages")
        idx = self._free_cpu[-1]
        if not 0 <= idx < len(self._host_page_free) or not self._host_page_free[idx]:
            raise RuntimeError("Host page stack and free flags disagree")
        self._free_cpu.pop()
        self._host_page_free[idx] = 0
        return idx

    def free_page_cpu(self, idx: int):
        if not 0 <= idx < len(self._host_page_free):
            raise RuntimeError(f"Invalid host page {idx}")
        if self._host_page_free[idx]:
            raise RuntimeError(f"Host page {idx} already restored")
        self._free_cpu.append(idx)
        self._host_page_free[idx] = 1


def warmup_index_conversion() -> None:
    """Compile Numba's per-process offload specialization before timed work."""
    import array

    import numpy as np
    from ssgrpo.engine.sparsespec_relocation import compiled_converter

    selected = np.array([[[7]]], dtype=np.int32)
    converted = compiled_converter()(selected, array.array("i", [7]), 1, 1, 1)
    if converted[0, 0, 0] != -1:
        raise RuntimeError("Offload-index warmup produced an invalid virtual index")


def contiguous_pop_count(stack, limit: int, direction: int) -> int:
    """Count a contiguous tail in pop order for upstream's range-copy kernels."""
    count = min(len(stack), limit)
    for i in range(1, count):
        if stack[-1 - i] != stack[-1] + direction * i:
            return i
    return count


class _BoundedAdmission:
    """Keep one partially parked victim, strict LIFO restoration and bounded KV.

    Only the latest inactive request may retain GPU pages. Draining it before
    parking another request avoids stranded-fragment deadlocks.

    ``reserve_full_cap`` (off by default) admits a request only if every live
    request's whole output cap plus draft headroom fits in GPU + host KV. That
    can never run out of memory but keeps concurrency far below the batch size.
    Without it, requests are admitted while the GPU has room, parked on the host
    under pressure, and a clear error is raised if both pools are exhausted.

    Under upstream's asynchronous scheduling the previous forward may still be
    running when admission moves pages, so every move first waits for the GPU,
    and a request whose verification result is still pending (STALL) is never
    parked.
    """

    reserve_full_cap = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.admit_policy != "offloading" or self.kv_pool.page_size != 1:
            raise ValueError("Bounded admission requires single-token-page offloading")
        # Stop admitting and restoring a little before the GPU pool is full, so a
        # request is not brought in only to be parked again an iteration later.
        self._headroom = 0 if self.reserve_full_cap else min(4096, self.kv_pool.capacity // 8)
        self._verify_limit = getattr(getattr(self.kv_pool, "kv_cache_class", None),
                                     "MAX_TOTAL_VERIFY_KV_LEN", None)
        self.admission_stats = {"policy": "bounded-lifo-v2", "reserve_full_cap": self.reserve_full_cap,
                                "offload_pages": 0, "restore_pages": 0,
                                "parked_requests": 0, "normal_restores": 0, "spec_restores": 0,
                                "spec_offload_pages": 0, "peak_resident_requests": 0,
                                "peak_live_requests": 0, "peak_reserved_pages": 0,
                                "peak_verify_kv": 0}

    def _quiesce(self):
        """Wait for an in-flight asynchronous forward before moving KV pages."""
        if self.async_on:
            import torch

            torch.cuda.synchronize()

    def _progress_error(self, message):
        return RuntimeError(f"{message}; active={len(self.active_requests)}, parked={len(self.offload_requests)}, "
                            f"free_gpu={self.kv_pool.num_free_pages}, free_host={len(self.kv_pool._free_cpu)}")

    def _needed(self, request, *, restored=False):
        if request.status.name == "NORMAL":
            cached = request.len_kv_cache + (len(request.kv_cache_ptr.indices_cpu) if restored else 0)
            remaining = request.len_token_ids - cached
            if remaining <= 0:
                raise self._progress_error("NORMAL request has no next input token")
            return min(remaining, self._args["chunk_size"])
        if request.status.name in ("DRAFT", "VERIFY"):
            return 1
        if request.status.name == "STALL" and self.async_on:
            return 0  # waits one iteration for its verification result
        raise self._progress_error(f"Unexpected request state {request.status.name}")

    def _active_demand(self):
        return sum(self._needed(request) for request in self.active_requests)

    def _reserved(self, request):
        return request.len_input + request.len_output + self._args["spec_stride"] + 1

    def _check_live(self):
        live = self.active_requests + self.offload_requests
        if len({id(request) for request in live}) != len(live):
            raise self._progress_error("Request appears twice in live queues")
        fragments = [request for request in self.offload_requests if request.kv_cache_ptr.indices]
        if fragments and (len(fragments) != 1 or fragments[0] is not self.offload_requests[-1]):
            raise self._progress_error("Only the latest parked request may retain GPU pages")
        reserved = sum(self._reserved(request) for request in live)
        if self.reserve_full_cap and reserved > self.kv_pool.capacity + self.kv_pool._MAX_CPU_CAPACITY:
            raise self._progress_error("Combined KV reservations exceed capacity")
        self.admission_stats["peak_live_requests"] = max(self.admission_stats["peak_live_requests"], len(live))
        self.admission_stats["peak_resident_requests"] = max(self.admission_stats["peak_resident_requests"],
                                                             len(self.active_requests))
        self.admission_stats["peak_reserved_pages"] = max(self.admission_stats["peak_reserved_pages"], reserved)
        return reserved

    def _offload_chunk(self, request):
        cache = request.kv_cache_ptr
        count = contiguous_pop_count(self.kv_pool._free_cpu,
            min(len(cache.indices), request.MAX_OFFLOADING_LEN), -1)
        if count <= 0:
            raise self._progress_error("Offload cannot make progress (GPU and host KV are both full)")
        self._quiesce()
        before = self.kv_pool.num_free_pages
        cache.offload(count)
        if self.kv_pool.num_free_pages - before != count:
            raise self._progress_error("Offload did not release the expected GPU pages")
        self.admission_stats["offload_pages"] += count
        if request.status.name in ("DRAFT", "VERIFY"):
            self.admission_stats["spec_offload_pages"] += count

    def _restore_all(self, request):
        cache = request.kv_cache_ptr
        self._quiesce()
        while cache.indices_cpu:
            count = contiguous_pop_count(cache.indices_cpu,
                min(self.kv_pool.num_free_pages, request.MAX_OFFLOADING_LEN), 1)
            if count <= 0:
                raise self._progress_error("Restore cannot make progress")
            before = len(cache.indices_cpu)
            cache.restore(count)
            if before - len(cache.indices_cpu) != count:
                raise self._progress_error("Restore did not release the expected host pages")
            self.admission_stats["restore_pages"] += count

    def add_request(self, request, is_restore=False):
        if is_restore and request.status.name == "NORMAL":
            # SpecScheduler rejects restored partial prefill. Its speculative
            # index and prefill pointer are already initialized and must survive.
            self.active_requests.append(request)
            self.admission_stats["normal_restores"] += 1
        else:
            super().add_request(request, is_restore=is_restore)
            if is_restore:
                self.admission_stats["spec_restores"] += 1

    def admit_requests(self, pending_requests):
        self._check_live()
        # Recompute demand after each removal. Upstream's stale sum can evict
        # every request even after enough space has become available.
        while self.kv_pool.num_free_pages < self._active_demand():
            if self.offload_requests and self.offload_requests[-1].kv_cache_ptr.indices:
                self._offload_chunk(self.offload_requests[-1])
            else:
                # A STALL request's verification result is still in flight (async only).
                candidates = [request for request in self.active_requests
                              if request.kv_cache_ptr.indices and request.status.name != "STALL"]
                if not candidates:
                    raise self._progress_error("No resident request can relieve GPU pressure")
                victim = min(candidates, key=lambda request: request.len_kv_cache)
                self.active_requests.remove(victim)
                self.offload_requests.append(victim)
                self.admission_stats["parked_requests"] += 1
        # Retain the upstream pointer for introspection; all movement is handled
        # here rather than by Request.offload's unbounded host allocation.
        self.offloading_request = (self.offload_requests[-1] if self.offload_requests
                                   and self.offload_requests[-1].kv_cache_ptr.indices else None)
        if self.offload_requests and len(self.active_requests) < self.max_batch_size:
            request = self.offload_requests[-1]
            needed = len(request.kv_cache_ptr.indices_cpu) + self._needed(request, restored=True)
            # With nothing running, restore as soon as it fits: headroom must not stall the queue.
            headroom = self._headroom if self.active_requests else 0
            if needed + headroom <= self.kv_pool.num_free_pages - self._active_demand():
                self._restore_all(request)
                self.add_request(request, is_restore=True)
                self.offload_requests.pop()
                self.offloading_request = None
        if (not self.offload_requests and pending_requests and self.prefilling_request is None
                and len(self.active_requests) < self.max_batch_size):
            request = pending_requests[0]
            capacity = self.kv_pool.capacity + self.kv_pool._MAX_CPU_CAPACITY
            headroom = self._headroom if self.active_requests else 0
            if ((not self.reserve_full_cap or self._check_live() + self._reserved(request) <= capacity)
                    and min(request.len_token_ids, self._args["chunk_size"]) + headroom
                    <= self.kv_pool.num_free_pages - self._active_demand()):
                request.attach_kv_pool(self.kv_pool)
                self.prefilling_request = request
                self.add_request(request)
                pending_requests.pop(0)
        self._check_live()
        if not self.active_requests and (pending_requests or self.offload_requests):
            raise self._progress_error("Admission has pending work but no runnable request")


    def prepare_forward_inputs(self):
        # Upstream's verification kernels write into a fixed buffer indexed by the
        # summed KV length of the requests verifying in this iteration, and do not
        # check it. Fail before that buffer could be overrun.
        if self._verify_limit is not None:
            total = sum(request.len_kv_cache + 1 for request in self.active_requests
                        if request.status.name == "VERIFY")
            if total > self.admission_stats["peak_verify_kv"]:
                self.admission_stats["peak_verify_kv"] = total
            if total >= self._verify_limit:
                raise self._progress_error(f"Verification KV in one iteration ({total}) exceeds upstream's buffer")
        inputs = super().prepare_forward_inputs()
        if inputs[0] is None and getattr(self, "spec_cache_args", None) is not None:
            # Async only: every resident request is waiting for its verification
            # result, so upstream skips the forward and, with it, the refresh of
            # the per-request KV index table that this iteration's top-k selection
            # reads by CURRENT position. If the resident list changed since the
            # last forward, the stale table points at another request's pages.
            self._refresh_selection_index_table()
        return inputs

    def _refresh_selection_index_table(self):
        import array

        import torch

        indices, indptr = array.array("i"), array.array("i", [0])
        for request in self.active_requests:
            indices.extend(request.kv_cache_ptr.indices)
            indptr.append(len(indices))
        if indices:
            self.spec_cache_args.update({
                "all_kv_indices_gpu": torch.frombuffer(indices, dtype=torch.int32).to(self.model.device),
                "all_kv_indptr_cpu": indptr})
