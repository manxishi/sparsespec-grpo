# SparseSpec build and validation

## Source pins

- SparseSpec: `5c9616c9af109ecec0fdf193221d3f5be6f05922`.
- Custom FlashInfer: `fd1c44a4f76431e019f796ba561c786edf5e8e7f`.
- RAFT: `c12777506b609275681b95fb147d8625fc452345`.
- RAPIDS CMake: `84f8cf8386ac56e3f4f9400f44e752345d8c2997`.

The Modal image downloads those sources and the submodules recorded by them.
It does not ship the developer's gitignored `scratch/` checkout. Source hashes
are verified before patches are applied. Patch functions require exact source
matches and fail on missing or ambiguous matches.

## Image under validation

CUDA toolkit 12.9.1, Python 3.12, torch 2.8.0, transformers 5.20.2. The torch
choice follows upstream's tested family. A's baseline records torch
2.14.0+cu130 and transformers 5.20.2. The different torch/CUDA stack must be
addressed before interpreting RQ3 trainer-time comparisons; no training arm is
being launched with this image yet.

RAFT is configured for SM90 (H100), Release mode, header-only RAFT with tests
and benchmarks disabled, with its dependencies installed under `/opt/raft`.
The custom FlashInfer source is installed without build isolation. CUDA JIT
compilation uses `TORCH_CUDA_ARCH_LIST=9.0` and at most four build workers.

## Local patches (version 1)

1. Load Qwen3's query/key normalization based on the HF architecture metadata,
   including when the checkpoint is stored at an arbitrary local path.
   Upstream uses a substring of the config path and can silently omit these
   learned normalization layers for cache paths or baseline repo names.
2. Import the vLLM custom all-reduce extension only if tensor-parallel custom
   all-reduce is actually requested. B's engine will use one GPU, so this code
   is unnecessary and no alternate vLLM build is installed.

Neither patch changes the intended sampling distribution or shared experiment
settings. A strict checkpoint loader and full-model probability parity checks
are still required before generation results are accepted.

## First GPU check

`modal run --detach --profile anniewang314 modal_app/sparsespec.py::main`

This requests one `H100!`, four CPUs and 8 GiB host RAM, with a 15-minute
function timeout, no retries, a single-container limit and a two-second idle
scaledown. CPU image-build stages precede the GPU check. Initial estimate:
less than one hour end to end and less than $5 including CPU image builds.
This estimate is not a measured cost.

The probe checks the GPU identity, Qwen3 normalization construction, custom
RAFT/FlashInfer top-k compilation, fused temperature sampling against a torch
reference at T=0.65 and T=1.0, and a synthetic rejection/recovery distribution.
It downloads no model weights and performs no training. Its JIT cache is
ephemeral; the generation image must bake kernel warmup before experiments.
Passing the probe is not equivalent to passing the engine wrapper checklist.

The lightweight connectivity check is registered on a separate app:
`modal run --profile anniewang314 modal_app/sparsespec.py::check_connectivity`.
It does not build the GPU app's dependency image.

Two independent agents reviewed the build and probe before execution. The
reviews caught invalid Modal build-resource arguments and a normalization probe
that bypassed the loader patch; both were corrected. The connectivity check
was isolated on its own app and RAPIDS CMake was pinned following review.

Status: **passed on H100 on 2026-11-29**. Evidence is in `probe.json`:

- Qwen3 architecture-based normalization construction passed.
- The custom RAFT/FlashInfer top-k extension compiled.
- Fused sampling picked the same tokens as the torch reference with the same
  random noise. Maximum probability error: 3.49e-10 at T=0.65, 2.91e-11 at T=1.
- Rejection/recovery over 16,384 samples produced frequencies
  [0.19836, 0.30005, 0.50159] for target [0.2, 0.3, 0.5].
- Actual torch runtime: 2.8.0+cu128 (CUDA runtime 12.8); compiler toolkit 12.9.1.
- Workspace billing snapshot: $0.12029516 metered, $0 billed after credits.
  Billing may lag; this is not a finalized invoice or a per-app cost attribution.
- Both app/container checks confirmed no containers remained running.

The first attempt stopped after a client disconnection before a probe result
returned. The detached retry reused the completed image and passed. Use detached
mode for subsequent remote work. No training, model-weight loading, or RQ1–RQ4
generation happened in either attempt.

## Wrapper audit: required integration work

The independent source audit found these issues to handle in B's adapter before
publishing any generation results:

- Upstream `run_inference()` hardcodes seed 330 and does not propagate the
  requested revision to weight loading. Resolve `ssgrpo.results.checkpoint(k)`
  with `snapshot_download` and load the local directory with `strict=True`.
- Model-size estimation parses the checkpoint path. Calculate memory from
  tensor/config dimensions instead of calling that estimator on snapshot paths.
- `SpecScheduler.is_request_complete()` misses EOS in short first verification
  rounds, can remove EOS itself, and does not reliably trim length overshoot.
  Start with a synchronous scheduler subclass that checks committed tokens only,
  includes the first EOS, and enforces the response cap.
- A draft appended to `Request.token_ids` is provisional. Count emitted tokens
  only when NORMAL or VERIFY commits them. Acceptance excludes the recovery or
  bonus token; final emitted-token totals must equal the returned response lengths.
- Phase logs must count all unfinished requests, including pending/offloaded
  requests. Gradual admission would otherwise falsely classify early prefill
  as a tail phase.
- The KV pool eagerly allocates host pinned memory at 1.5 times GPU KV capacity.
  Budget and record that allocation explicitly for smoke tests and experiments.
- Cache metadata lives on classes and can outlive model instances. Disk reload
  must discard every old cache, including selection and offload metadata.
- Upstream merges Q/K/V into `self_attn.wqkv`, and gate/up into `mlp.w12` (gate
  first). In-place reload needs explicit key conversion and shape validation,
  followed by the agreed cold-vs-updated log-probability check.

These are source findings, not measured generation results. The wrapper is not
implemented or declared ready by this build milestone.

## Controlled numerical validation (2026-11-30 UTC)

Further implementation and evidence live on `b/engine`; the wrapper has not
been declared ready. Two independent agents reviewed every code change before
execution. The current local suite has 74 passing tests, one skip because local
torch is absent, and five slow tests deselected.

The first wrapper runner referenced a nonexistent held-out `solution` field;
it now uses the frozen `answer` field to construct fixed diagnostic text. The
next run stopped on a local HF-bf16 absolute-logprob diagnostic of 0.04105
against a 0.03 limit. The human authorized bounded investigation after the
two unsuccessful validations.

- `results/sparsespec-numerics-v1/`: all 227 merged native tensors match HF
  exactly. Single-input tests identify norm and activation intermediate-rounding
  differences. Reference arithmetic controls reduce the full-model gap but do
  not eliminate it. These controls do not replicate every FlashInfer instruction.
- `results/sparsespec-verify-v1/`: sixteen actual VERIFY attention calls match
  explicit causal fp32 attention on identical post-RoPE Q/K/V to about 0.16–0.24%
  relative RMS. The unmasked negative control differs much more. Direct in-place
  versus cold reload and disk reload both match exactly; the trained checkpoint's
  visible change is 0.049423 mean absolute logprob difference.
- `results/sparsespec-calibration-v1/`: chunk-size comparisons first diverge at
  attention; same-input first-layer projection GEMMs match exactly. Four frozen
  baseline responses, totaling 13,949 tokens, have signed response-only NLL
  difference +0.001199 nats/token against their saved vLLM scores.

The 0.03 diagnostic remains unmet. Absolute logprob differences on selected
fixed tokens are not KL divergence or the common-scorer RQ4 NLL comparison.
These tests support numerical contributions without proving that all residual
differences are numerical or that the sampling distributions are equivalent.
The shared cold-vs-in-place criterion and pre-registered RQ4 margins are unchanged.

## Bounded cache admission (adapter 2)

The upstream offload scheduler reused stale next-forward demand after removing
requests, rejected restored partial NORMAL prefill, allocated host pages without
checking available capacity, and required more than 1,024 free GPU pages to
restore any request. That last condition cannot hold in a 512- or 1,024-page
pressure pool. Its bulk copy routines additionally require contiguous CPU IDs.

The owned adapter now recalculates actual next-forward allocations after each
parking decision. It reserves each live request's full prompt, output cap and
draft headroom against combined GPU/host KV capacity before admission. Parking
and restoration preserve speculative state and the prefill pointer. Restoration
uses actual host-page count plus next-forward demand.

Strict LIFO restoration and at most one parked request retaining GPU pages avoid
stranded-fragment deadlocks. Transfers are bounded by free destination pages and
split into contiguous CPU-ID runs in both directions. A zero-progress state
raises an explicit error with queue and capacity counts. Metadata identifies
`bounded-lifo-v1` and records actual movement, restoration and reservation peaks.

The offload-index Numba specialization is warmed in each engine constructor,
outside timed rollouts. Conservative reservations can limit concurrency even
when a request eventually stops early; the team must agree the study memory
budget before interpreting performance comparisons.

Real-model pressure smoke passed all six mode/profile combinations on H100:
`results/sparsespec-pressure-v1/`. The 512-page GPU/768-page host pool forced
partial NORMAL prefill and speculative offload/restoration. All 24 responses
completed and every scenario recovered all pages. A seven-page fragmented-ID
KV roundtrip preserved the tested bf16 bytes exactly in each mode. This is
small-cache smoke evidence; selected-index equivalence, the full training-batch
sanity check and the GRPO-loop weight-sync test remain separate requirements.

## Matched reference and shared-loop sync

`results/sparsespec-matched-v2/` reproduces every native layer output,
full-vocabulary logit and shifted target logprob exactly across four fixed
scoring cases using HF's model graph with jointly matched primitives. The
reference independently owns its weights, KV buffers, page table and positions.
This explains the tested stock-HF gaps by the replacement bundle, rather than
identifying a particular operator as the entire cause. It does not independently
validate shared kernels, arbitrary trajectories or sampling equivalence.

Independent fp32 attention/RoPE checks cover all 28 layers and chunk boundaries
(1,092 layer/chunk comparisons). The legacy short-text 0.03 stock-HF diagnostic
remains unmet. V1's long stock-HF controls used the newer local cache keyword
against pinned Transformers 5.20.2 and are explicitly labeled invalid. V2 selects
the actual explicit forward parameter and verifies every layer's cumulative
cache length after every chunk; regression tests protect that check.

`results/sparsespec-loop-sync-v1/` passed the unchanged shared
`LoopConfig(sync_test=True)` test on 2× H100 80 GB. In-place versus cold logprob
gap was 0.0 and the visible update was 0.340401; secondary checks passed. This
confirms trainer/engine GPU placement and two-GPU access. Zero GRPO rollout
steps were run, and temporary test weights were not committed. The local suite
now has 78 passed, one skipped and five slow tests deselected. All changed code
received two independent reviews before execution, and final app/container
checks confirmed no running containers. Full 16×8 sanity and study validation
remain pending.

## Coverage correction after independent review

The initial VERIFY collector audited only early rounds with contexts below the
minimum draft budget. Its later global sparse-draft count did not establish an
audited verification after sparse drafting. V1's README now records that limit;
raw outputs are unchanged.

`results/sparsespec-verify-v2/` uses stable request IDs to associate actual sparse
DRAFT loading with that request's next VERIFY. Early full-context rounds do not
consume the audit budget, and every selected round needs both required layers.
The H100 run records eight complete request-rounds across four IDs: each source
draft loaded 136 positions from a 141–151-position context, and the following
verification was audited at both first and last layers. All 16 local fp32
attention comparisons completed, with 0.25–0.31% relative RMS differences.
Reload checks passed again. Both reviewers inspected the evidence; 85 local
tests pass. This closes the identified coverage gap, without establishing
long-context/offload probability correctness or sampling equivalence.

## Full 128-response sanity

The twice-reviewed runner `04fe5a7` completed the first seed-0 training batch
through C's unchanged harness: `results/sparsespec-sanity-seed0-v1/`. Prompt
fingerprint matched vLLM exactly. All 128 response ordering/EOS/cap checks and
the 875,743-token log total passed. Reward was 97/128, identical to the baseline
count; mean length 6,841.742 versus 6,920.148, truncation 14/128 versus 12/128.
Complete sample-0 responses from all prompts show coherent math, ordinary model
errors and capped reasoning. Draft acceptance was 69.9164%.

The run exercised 27 speculative restorations, moving 87,647 pages in each
direction, with peak 19 live requests under full-cap reservations. GPU/host KV
allocations were 14/21 GiB; sampled device peak 22.195 GiB and summed host RSS
peak 61.379 GiB (which can double-count shared pages). Generation took
1,664.847 s, versus vLLM's 210.839 s with different memory/execution settings.
This completes the batch sanity criterion, not a study speed/equivalence test.
The subsequent investigation below measured the host-free bottleneck and found
a separate selected-page defect, so this old acceptance is not RQ2 evidence.
Shared memory accounting, software-stack comparability and
the legacy stock-HF short-text diagnostic remain unresolved. Local tests:
98 passed, one skipped, five slow tests deselected.

## Measured restoration bottleneck and adapter 4

`results/sparsespec-profile-v1/` directly measured **255.783 s in 46,816 host-
page frees**, inside **256.013 s across nine restores**. Upstream linearly scans
its roughly 196K-entry free-page array before each append. Adapter 3 retains
the exact array push/pop order while checking membership with one byte flag
per page. In `results/sparsespec-profile-v2/`, **70,432 frees took 0.01810 s**
and **14 restores took 0.27788 s**, eliminating that measured CPU cost. The
different partial runs do not supply an end-to-end speedup ratio. Peak live
requests remained 19; eager model submission dominated after the fix.

Further review found that the old sparse selected-index converter assumes
ordered selection while Pillar top-k is unsorted. Physical IDs can survive
offload as stale addresses. Adapter 4 uses an identity map independent of order,
keeps selected metadata entirely on CPU while parked, and restores the complete
list after the final KV chunk. This also handles more selected entries than
offloaded KV pages. The compiled converter is warmed before timed generation.

`results/sparsespec-pressure-v3/` reproduces the actual old converter's
`[7,2,8] -> [-3,-8,8]` error and the fixed `[-3,-8,-2]` result. Four real H100
checks force 37 or 256 KV pages to different physical addresses and preserve
all **53,550 selected logical IDs**, including every sparse layer/head. All KV
byte comparisons and six complete generation-pressure scenarios passed. The
partial cases use multiple chunks with 119 selections versus 37 moved pages;
full cases additionally force fragmented host ranges. Both reviewers checked
the raw evidence; all new code was reviewed twice before execution. Local tests:
**117 passed, one skipped, five deselected**.

The relocation defect concerns intended draft attention; it alone does not
prove final sampling bias under exact rejection sampling. These bounded checks
do not replace model-probability or RQ4 validation. Earlier acceptance using the
old converter is provisional. Corrected full sanity completed separately as
`results/sparsespec-sanity-seed0-v2/`: 128 responses, 95 correct, 6,581.516 mean
tokens, 13 caps, all 842,434-token/log and stop/order checks passed. All pages
and free flags recovered after 12 speculative restorations and 67,253 pages
moved each way. Runtime 1,124.981 s (18.75 min), versus the earlier 27.75 min,
is descriptive because trajectories differ. Peak live requests remains 19.
Study memory/software accounting and production performance preparation remain
pending; this is not a sampling-equivalence or production speed result.

## Controlled capacity screening

`results/sparsespec-capacity-v1/` compares 131,072 and 245,760 KV pages in four
fresh workers, small–large–large–small, on the same H100/container with four CPUs
and 128 GiB requested host RAM in both conditions. Each prefix excludes 1,024
warmup iterations, measures 240 seconds and is discarded. The first training
batch/settings/checkpoint are unchanged; production engine defaults are unchanged.

Mean partial-window throughput rose from 782.648 to 1,501.693 tokens/s (1.919×),
with time-weighted residency 18.209 to 36.790 and peak live requests 19 to 37.
Iterations remained about 17 ms. Both reviewers independently reproduced all
raw iteration/utilization summaries. GPU busy time was about 30.3% versus 35.0%,
not a measure of compute occupancy. Higher capacity allocates 26.25/39.375 GiB
GPU/host KV; reported peaks were about 35.8 GiB device and 92.9 GiB summed RSS.
Cgroup memory data were unavailable; summed RSS can double-count shared pages.

These are different partial trajectories/context mixtures, with only two
repetitions each. The result supports a complete-batch follow-up, not an RQ1
speed claim or quality/equivalence conclusion. The separate `capacity_sanity`
entrypoint uses the existing full sanity checks at 245,760 pages and 128 GiB
requested host RAM. It was reviewed twice before execution; all 126 fast tests
passed (one skipped, five slow tests deselected). Final research memory/software
accounting and production warmup remain pending.

## CUDA graph readiness: static assessment only

Two independent reviewers inspected the pinned source and current adapter;
no graph capture or GPU experiment was run. Changing the scheduler flag alone
does not enable replay. `_setup_pool` constructs an eager `CUDAGraphModelWrapper`;
upstream explicitly calls a separate capture method in
[`serve/run.py`](https://github.com/sspec-project/SparseSpec/blob/5c9616c9af109ecec0fdf193221d3f5be6f05922/serve/run.py#L391).

The capture path in
[`graph_model.py`](https://github.com/sspec-project/SparseSpec/blob/5c9616c9af109ecec0fdf193221d3f5be6f05922/serve/model/graph_model.py#L185)
checks exact class identity against `PillarCachePtr` and accesses that base
class's selected-index buffer. B creates and initializes a separate subclass
per pool. Capture integration must recognize the actual subclass and use its
buffers; changing only the class test would be insufficient. Bare `capture()`
also leaves `max_padded_ratio=0`, whose strict selection test prevents replay
even at an exact captured size. Dispatch buckets count flattened input tokens,
not resident requests.

A bounded next diagnostic should capture one exact token-count bucket in a
disposable worker, covering both pool phases with actual sparse metadata and
pool-class buffers. Preserve RNG state around random dummy capture inputs,
require positive replay-hit counts, and compare eager/replay full-vocabulary
logits on valid NORMAL/DRAFT/VERIFY layouts. Change context/page-table contents
and force relocation before a short timing window. Pool recreation on reload
also requires discarding and recapturing graphs against the new addresses.

Synchronous scheduling is not by itself evidence of incompatibility, but
variable query layouts and mutable metadata require those numerical checks.
Graphs would cover model execution; host attention planning, sampling and
rejection remain outside capture. No acceleration is established by this
static assessment, and production graph settings remain unchanged.

## Complete larger-cache follow-up

`results/sparsespec-sanity-kv245760-v1/` completed from twice-reviewed
`25147f7`, using the unchanged shared sanity harness with explicit capacity
245,760 and 128 GiB requested host RAM. All 128 ordering/EOS/cap checks passed,
and 851,321 saved tokens match 44,029 log records. Reward was 97/128, mean
length 6,650.945 and ten caps. Every page/free flag recovered after 85 restores,
moving 99,528 pages each way. Both independent evidence/preview reviews passed.
Peak device/summed host RSS was 35.838/93.143 GiB, with the usual RSS caveat.

The complete rollout took **1,205.852 s (20.10 min)**, versus **1,124.981 s
(18.75 min)** for the corrected default. Full-batch time fell about 63 s, but
tail time rose about 144 s. The run already differs from ABBA in the early
prefix: after 1,024 iterations, its next 240 s average **950.997 tokens/s and
27.668 ms/iteration**, versus approximately 1,502 tokens/s and 17.5 ms for the
larger ABBA trials. Similar slower iterations persist through most of the run;
no interval exceeds one second. Thus the issue is not confined to late contexts.

Saved timestamps do not identify the CPU/GPU or environment cause. Different
trajectories and containers/host requests also prevent an isolated capacity
effect estimate. The larger cache is **not adopted as the default**. Before
further scaling, profile the latency discrepancy and validate any graph path
separately. Quality is bounded sanity, not RQ4 equivalence. Final app/container
checks confirmed zero tasks and no running containers; no research/training
arm was launched.

## Adapter 5: the baseline's settings (2026-11-30 UTC)

**Why.** Adapter 4 generated the first training batch at 749 tokens/s against
vLLM's 4,201. `results/sparsespec-upstream-ref-v1/` ran upstream's own entry
point on the same batch: 5,632 tokens/s with CUDA graphs, async CPU scheduling
and all 128 requests resident; 4,085 with graphs but no async; 2,440 with neither. With
adapter 4's settings, speculation was a net loss (`results/sparsespec-sanity-full-v1/`).

**What changed** (`ssgrpo/engine/sparsespec_engine.py`, `sparsespec_memory.py`):

- CUDA graphs are captured against each pool's own cache subclass, with the RNG
  state restored after capture. Upstream captures input-token batch sizes 1..640
  and pads a batch up to the next size.
- The tracking scheduler accepts upstream's async scheduling: the newest token
  of a plain-decoding request is a placeholder until the next iteration, and a
  verification result lands one iteration late (request state STALL).
- The KV pool is 524,288 tokens (56 GiB) and admission no longer reserves every
  request's full output cap, so a whole rollout is resident. Under pressure the
  bounded-LIFO parking of adapter 2 still applies; it now waits for any in-flight
  forward before moving pages and never parks a STALL request. If GPU and host KV
  are both full the rollout fails with a clear error. `reserve="cap"` restores
  the old rule.
- A per-iteration guard fails the rollout before upstream's unchecked 256K-token
  verification buffer could be overrun (peak seen on the step-1 batch: 57,197).
- In-place weight sync keeps the pool and its graphs, and the checkpoint loader
  skips upstream's random initialisation: the engine's weight load takes 2.8 s
  (a whole sync in the training loop, with the trainer's export, averaged 4.9 s).
- Diagnostics written for the old mode pin it through `LEGACY_KWARGS`.

Two agents reviewed the change before any GPU run. They found a crash path in
plain-decoding mode (upstream's prepare-time completion check on a restored
request) and an upstream quirk (a stale KV index table in an iteration where
every request is waiting on verification); both are fixed with tests.

**Validation** (each folder has a README):

| Folder | Question | Result |
| --- | --- | --- |
| `sparsespec-sanity-fast-v1` | Speed and quality on the step-1 batch | 151.3 s, 5,638 tok/s (1.34× vLLM), 98/128 correct, GPU peak 67.4 GiB |
| `sparsespec-fastmode-v1` | Same samples as the previous mode, also under memory pressure? | NLL gaps ≤ 0.0054 nats/token; about 8,000 pages parked and restored (its `meta.json` status is `failed` because of the badly designed freshness part) |
| `sparsespec-fastmode-v2` | Does generation use new weights after an in-place sync? | Yes: in-place median 0.062 vs stale signature 0.200, cold 0.058 |
| `sparsespec-graph-sync-v3` | Same, for every tensor, on prefill logits (no sampling) | Graph vs cold graph 0.0; eager vs cold eager 0.0 |
| `sparsespec-loop-sync-v3` | Shared weight-sync test, 2× H100, small engine (4 requests, 8,192-token pool) | Pass, gap 0.0, change 0.339 |

Two first attempts failed because the checks were wrong, not the engine; their
folders (`sparsespec-fastmode-v1` freshness part, `sparsespec-graph-sync-v1`)
say why. One numerical fact to carry into the report: when a batch is padded up
to a captured graph size, log-probabilities differ from the unpadded eager path
by 0.03–0.08 on average on two short probes, and the padded path is no further
from a stock fp32 model than the eager one (0.048 vs 0.051; 0.043 vs 0.060;
`sparsespec-graph-sync-v2`). That is consistent with bf16 rounding from a
different batch shape.

Not yet shown at scale: parking under the new settings has only run on a small
pool, and no sync has followed a rollout that parked pages or used the training
configuration. `sparsespec-scale-pressure-v1` and the RQ3 smoke run cover these.

**Costs and limits to report.**

- Host memory: upstream pins 1.5× the GPU pool, rounded up to 128 GiB; host RSS
  is about 160 GiB (vLLM: 14.6 GiB). The step-1 batch never used the host pool.
- The largest rollout that fits is 1.31M resident tokens (GPU + host). Baseline
  training steps peaked at 0.23–0.56M (2 of 100 above the 524,288-token GPU pool);
  C's RQ4 sets would need 0.74–0.83M at 128 concurrent requests and about 1.4M
  at 256, so RQ4/RQ2 run at 128 and always park some requests on the host.
- No prefix sharing: each of a prompt's 8 samples prefills separately. Prompts
  are 60–200 tokens against thousands of response tokens.
- Images: jobs so far reuse `im-3MJZuCCADcIv4wByOZ6y82` through
  `SPARSESPEC_DIAGNOSTIC_IMAGE`, which exists only in B's workspace. The portable
  image definition in `modal_app/sparsespec.py` rebuilds it anywhere.

