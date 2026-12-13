# Adapter 4: unsorted selected-page relocation validated

Code `fc4c039`, one pinned H100, same six generation pressure scenarios as v2,
plus four targeted selected-index relocation checks. App
`ap-k4mEpqjgHgS4oZ3ebUsPwb`, call `fc-01M8NE8SF755W953JNV4KVWD41`.
Both agents reviewed all new code before execution. Local fast tests:
117 passed, one skipped, five slow tests deselected.

## Reproduced defect and fix

The pinned upstream converter assumes selection order follows cache order.
Pillar's top-k indices are unsorted. With physical pages `[0,...,9]` and GPU
selection `[8,2,7]`, offload reverses selection to `[7,2,8]`. The actual old
Numba function produced `[-3,-8,8]`: page 8 remained a stale physical address.
The new compiled identity map produced the correct `[-3,-8,-2]`.

Partial moves need an additional fix: moving only the last N selected entries
does not guarantee that all entries referring to the removed N KV pages leave
the GPU. Adapter 4 parks the complete selected list on CPU at first offload,
updates every matching physical ID independently on each chunk, and restores
the complete list only after all KV pages return. This also handles a selected
list longer than the number of offloaded KV pages. The synchronous scheduler
never executes a request while it is parked. Page push/pop order, sampling
settings and the full-cache implementation are unchanged; adapter 3's checked
host-page flags are retained.

## Forced physical relocation

Each test initializes 256 real bf16 KV pages and 119 unsorted selections per
head, with nine newest positions excluded. The full selected test's host free-ID
fragmentation forces range splitting; the partial test uses 17/17/3-page chunks
(its swap undoes the earlier raw-KV test's permutation). The test reserves every
freed old physical page, making restoration use different physical addresses.
It checks complete KV-byte equality and converts the returned selected IDs
back to logical positions for comparison.

| Mode/case | KV pages moved to new physical IDs | Selected identities checked | Result |
| --- | ---: | ---: | --- |
| sparse / partial | 37 | 119 × 28 layers × 8 KV heads | exact |
| sparse / full | 256 | 119 × 28 layers × 8 KV heads | exact |
| streaming / partial | 37 | 119 × 1 shared layer/head list | exact |
| streaming / full | 256 | 119 × 1 shared layer/head list | exact |

All **53,550 selected logical-position comparisons** passed, along with all
four KV-byte comparisons. All selection returned to GPU, no selection remained
on CPU, and all pages/free flags were recovered. `meta.json` preserves every
per-head logical list before/after and the actual old/new physical page IDs.

Two independent reviewers checked all 450 unique layer/head records, every
before/after entry, forced physical-page changes, and all six sample/log sets.
The partial sparse cases include 6–20 moved selected pages per head; the full
cases move all 119 selections per head. This confirms meaningful relocation
coverage rather than merely checking selected entries that stayed resident.

## Generation pressure

All six scenarios completed four responses each (24 total) and recovered every
GPU/host page and free flag. Prefill scenarios moved 432 pages each way and
restored partial NORMAL requests three times per mode. Decode scenarios moved
645 / 641 / 662 pages each way for sparse / full / streaming; each restored
three requests. The original fragmented seven-page KV byte checks also passed
in every mode. Raw samples and shared-schema engine logs are included.

Final checks found the app stopped with zero tasks and no running containers.

## Interpretation limits

This proves the selected-identity invariant in the tested full/partial,
fragmented, multihead scenarios and reproduces/corrects the concrete upstream
counterexample. It is not proof for every history, post-offload model probability,
sampling equivalence or comparative speed. The old defect directly affects
intended draft attention; it alone does not prove final target-distribution bias,
because exact rejection sampling can correct an arbitrary draft distribution.

The new synthetic KV data consumes RNG before generation; these v3 response
sets must not be expected to match v2 bit-for-bit. The cause of all previous
sparse cross-run differences remains unestablished. Earlier v1/v2 pressure and
sanity outputs remain preserved, with their limits documented. A fresh full
128-response sanity with adapter 4 is recorded separately.
