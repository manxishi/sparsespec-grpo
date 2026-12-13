"""Relocate selected pages by identity, independent of top-k output order."""

from __future__ import annotations

from functools import lru_cache


def convert_selected_indices(selected, indices, count, host_count, length):
    """Convert physical IDs in the removed KV tail to negative logical offsets.

    Existing negative offsets and resident physical IDs may occur in any order.
    This Python reference is also compiled with Numba outside timed generation.
    """
    if not 0 <= count <= selected.shape[0] or not 0 < length <= len(indices) or host_count < length:
        raise ValueError("Invalid selected-index relocation bounds")
    resident = set(indices)
    moved = {}
    for k in range(length):
        moved[indices[len(indices) - k - 1]] = -(host_count - length + k + 1)
    for pos in range(count):
        for layer in range(selected.shape[1]):
            for head in range(selected.shape[2]):
                physical = selected[pos, layer, head]
                if physical < 0:
                    if -physical > host_count:
                        raise ValueError("Selected virtual offset exceeds host history")
                else:
                    if physical not in resident:
                        raise ValueError("Selected physical page is outside owned KV")
                    if physical in moved:
                        selected[pos, layer, head] = moved[physical]
    return selected


@lru_cache(maxsize=1)
def compiled_converter():
    from numba import njit

    return njit(convert_selected_indices)


class _RelocatableSelection:
    """Sparse/streaming cache mixin for the adapter's synchronous parked queue.

    Park all selected IDs on the CPU at the first KV offload. Restore them only
    after all KV pages return. A request cannot run during this parked interval.
    This handles selections that are neither sorted nor within the removed tail.
    """

    def offload(self, length):
        length = min(length, len(self.indices))
        if self.page_size != 1 or length <= 0:
            raise ValueError("Need positive single-token-page offload")
        for _ in range(length):
            self.indices_cpu.append(self.kv_pool.alloc_page_cpu())
        self.kv_pool.offload(self.indices[-length:], self.indices_cpu[-length:][::-1])
        # Moving only min(length, selected_count) is unsafe for unsorted top-k:
        # an entry left on GPU could refer to a page removed from the KV tail.
        count = self.len_selected_indices_gpu
        if count:
            start = self.len_selected_indices_cpu
            self.selected_indices_buffer_cpu[start:start + count] = (
                self.selected_indices_buffer_gpu[..., :count].flip(dims=[-1])
                .permute(2, 0, 1).cpu().numpy())
            self.len_selected_indices_cpu += count
            self.len_selected_indices_gpu = 0
        compiled_converter()(self.selected_indices_buffer_cpu, self.indices,
                             self.len_selected_indices_cpu, len(self.indices_cpu), length)
        self.retract_tokens(length)
        return len(self.indices)

    def restore(self, length):
        import torch

        length = min(length, len(self.indices_cpu))
        if self.page_size != 1 or length <= 0:
            raise ValueError("Need positive single-token-page restore")
        self.allocate_tokens(length, restore=True)
        self.kv_pool.restore(self.indices_cpu[-length:][::-1], self.indices[-length:])
        for _ in range(length):
            self.kv_pool.free_page_cpu(self.indices_cpu.pop())
        if not self.indices_cpu:
            count = self.len_selected_indices_cpu
            if self.len_selected_indices_gpu:
                raise RuntimeError("Parked selection unexpectedly remained on GPU")
            if count:
                # Selected IDs can outnumber offloaded pages. Restore all IDs
                # at this boundary, even when the final KV chunk is very small.
                self.selected_indices_buffer_gpu[..., :count] = (
                    torch.from_numpy(self.selected_indices_buffer_cpu[:count])
                    .to(device=self.kv_pool.device, non_blocking=True).permute(1, 2, 0).flip(dims=[-1]))
                self.len_selected_indices_gpu = count
                self.len_selected_indices_cpu = 0
                selected = self.selected_indices_buffer_gpu[..., :count]
                mask = selected < 0
                physical = torch.frombuffer(self.indices, dtype=torch.int32).to(
                    device=self.kv_pool.device, non_blocking=True)
                selected[mask] = physical[selected[mask]]
        return len(self.indices_cpu)
