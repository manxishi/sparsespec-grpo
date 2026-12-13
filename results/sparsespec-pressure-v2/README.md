# Adapter 3 host-page allocator pressure validation

Code `dd8bffd`, completed on one pinned H100 with the same six scenarios as
`sparsespec-pressure-v1`. App `ap-JO8CsvPVck8Sy0YCqXNShc`, call
`fc-01M8NCWJQJNVCWR2SF3MJRNEPY`. Two independent agents reviewed every new
code change before execution. Local fast tests: 109 passed, one skipped,
five slow tests deselected.

Adapter 3 replaces the upstream per-page linear array membership check with
one free/allocated byte flag per host page. It retains the original array
stack and its exact push/pop order. A 2,000-transition pure-Python replay
matches upstream allocation order/state exactly. Double-free, invalid-index,
exhaustion, corrupt-flag and fresh-pool guards have regression coverage.
The sampling, KV copy kernels, scheduler admission policy and memory budgets
are unchanged. Full generation additionally checks all host flags are free.

## Real-model checks

Every mode uses 512 GPU pages and 768 host pages, two prompts × two samples,
with separate partial-prefill and decode pressure scenarios. All six passed:

| Mode | Prefill pages moved each way | NORMAL restores | Decode pages moved each way | Decode restores |
| --- | ---: | ---: | ---: | ---: |
| sparse | 432 | 3 | 645 | 3 speculative |
| full | 432 | 3 | 641 | 3 NORMAL |
| streaming | 432 | 3 | 683 | 4 speculative |

All 24 responses completed, token/log totals agree, and every scenario
recovered all GPU/host pages and free flags. The explicit fragmented-ID
roundtrip in each mode preserved seven tested bf16 KV pages byte-for-byte.
The engine reports `host_page_freelist="checked-byteflags-v1"` and version
`5c9616c9af10-patch1-adapter3`.

An independent evidence review confirmed response counts/order, token bounds,
EOS/cap rules, log token/draft totals, positive balanced offload/restoration,
and the three KV byte roundtrips. Final app/container checks found the app
stopped with zero tasks and no running GPU containers.

## Limits

This is cache/allocator smoke evidence, not a quality, equivalence or speed
benchmark. Comparing raw samples against the older pressure run shows exact
matches for full and streaming modes, but differences in sparse-prefill
sample 2 and all four sparse-decode samples. The source of those sparse-only
cross-run differences is not established. Static reviews found no allocator
order or RNG change, but these runs must not be described as bit-identical
or as proof that the sampling distribution is unchanged. Sparse repeatability
and long-context/post-offload probability validation remain separate work.

Raw remote metadata, samples and shared-schema engine logs are preserved.
No original pressure outputs were edited or overwritten.
