# Full first-training-batch sanity

**Later limitation:** subsequent source review found a preexisting sparse
selected-page remapping defect after offload. This run used the old conversion;
its successful structural/quality sanity does not establish correct selected
cache identity. Its acceptance numbers must not be used as an RQ2 result for
the intended algorithm. Adapter 4 corrects the defect and passes targeted
logical-identity relocation checks in `results/sparsespec-pressure-v3/`; a fresh
full sanity is `results/sparsespec-sanity-seed0-v2/`. Raw outputs here are unchanged.

Completed 2026-11-30 UTC on one NVIDIA H100 80 GB. Code `04fe5a7`
received two independent static reviews before execution; local tests were
98 passed, one skipped and five slow tests deselected.

Run with the verified workspace image:

```bash
SPARSESPEC_DIAGNOSTIC_IMAGE=im-3MJZuCCADcIv4wByOZ6y82 .venv/bin/modal run --detach --profile anniewang314 modal_app/sparsespec.py::sanity --run sparsespec-sanity-seed0-v1
```

App `ap-EMyECZuQrY2Y1Ci0L972Lt`; call
`fc-01M8N9KQSNKZ4CKJ9KABE0DGWW`. Public baseline checkpoint `step-000`,
first seed-0 training batch, 16 prompts × eight samples, pure T=1 sampling,
16,384-token cap. No training update occurred. The shared harness and reward
function are unchanged. The exact prompt fingerprint, `28301ff68204e563`,
matches C's vLLM first-batch run.

| Quantity | SparseSpec sanity | vLLM first batch |
| --- | ---: | ---: |
| Reward | 97/128 = 75.78125% | 97/128 = 75.78125% |
| Mean response tokens | 6,841.742 | 6,920.148 |
| Truncated responses | 14/128 = 10.9375% | 12/128 = 9.375% |
| Total output tokens | 875,743 | 885,779 |
| Rollout seconds | 1,664.847 | 210.839 |

The reward is in the baseline range, mean length differs by −78.406 tokens,
and truncation differs by +1.5625 percentage points. These descriptive numbers
from one training batch do not establish statistical equivalence.

All 128 saved responses passed prompt-major identity/sample-index, length,
first-EOS, final-EOS and stop/cap checks. There were 114 EOS stops and 14 cap
stops. Engine-log emitted tokens exactly match the 875,743 saved token IDs.
The engine also checked recovery of every GPU/host KV page before returning.
Draft acceptance was 743,071/1,062,799 = 69.9164%; this denominator includes
all verified proposals, including any beyond an eventual EOS/cap.

`response_previews.json` contains sample 0 from every prompt and the longest
response (already among those samples), without selection by reward. Reading
these shows recognizable mathematical reasoning, formatted answers and normal
model mistakes. For example, the square/circle area-ratio response derives
π/4; the compound-interest response derives 300; the two wrong stopped
previews misunderstand diagram geometry. The capped floor-function response
revisits unsuccessful reasoning until cutoff. No obvious encoding corruption
or response splicing was observed. This inspection does not certify every
reasoning step as mathematically correct.

Two independent agents subsequently checked the saved evidence. Both reproduced
the prompt/sample/token counts, EOS/cap rules, rewards and acceptance totals,
and inspected complementary response previews. One also noted that the cylinder
response reaches the rewarded 12.1 answer despite incorrect intermediate
formula/arithmetic in its final exposition. Reward checks the final answer,
not the validity of every proof step. Both approved the bounded sanity result,
with no equivalence or speed conclusion. Final Modal checks found the app
stopped with zero tasks and an empty container list.

## Runtime and memory limitations

This configuration took about 27.75 minutes to generate, substantially longer
than vLLM's roughly 3.51 minutes. It is not a study speed comparison: execution
is eager, prefix caching is off, first-use kernels may compile, and conservative
full-cap reservations limited peak live requests to 19 despite a 128-sequence
scheduler limit. The GPU KV allocation is 14 GiB and host KV allocation 21 GiB.
There were 27 speculative restorations, moving 87,647 pages in each direction.

The shared memory sampler recorded 22.195 GiB peak device use and 61.379 GiB
summed host RSS across parent and children. Summed RSS can count shared pages
more than once; it is not a cgroup-memory peak. Host RAM was requested at
64 GiB. These memory budgets differ from vLLM's and need explicit study
accounting before performance claims. The torch/CUDA stacks also differ.

A follow-up static review identified a potentially expensive linear free-host-
page membership scan in upstream `KVPool.free_page_cpu`. It has not been
profiled as the cause of this runtime and no performance patch was applied.
Profile/warm the production paths and settle memory accounting before scaling
to research jobs. The separate legacy stock-HF short-text diagnostic remains
unmet, and the pre-registered RQ4 equivalence experiments remain pending.

## Files

- `meta.json`: unmodified remote report, full settings, environment, counters,
  shared-harness summary and structural checks. Its quality-review field
  describes the state when the GPU function returned; subsequent reading is
  recorded here.
- `prompts.json`: exact ordered prompt IDs, token IDs and gold answers.
- `samples/train-step1.jsonl.gz`: all 128 raw response IDs and per-sample rewards.
- `engine_logs/train-step1.jsonl.gz`: all 75,932 shared-schema scheduler records.
- `response_previews.json`: complete decoded selected responses.

Both JSONL files use deterministic gzip level 9 with zero timestamp, as written
by the shared harness. Every file is below 50 MB. No checkpoint weights or
credentials are included.
