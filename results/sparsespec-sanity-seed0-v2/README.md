# Corrected full-batch sanity: adapter 4

Completed 2026-11-30 UTC with both B-side cache fixes: O(1) checked host-page
frees and order-independent selected-page relocation. Code revision
`54b73bd` contains adapter 4 (`fc4c039`). Every new code change received two
independent reviews before execution; 117 fast tests passed (one skipped,
five slow tests deselected). No training update was performed.

Command:

```bash
SPARSESPEC_DIAGNOSTIC_IMAGE=im-3MJZuCCADcIv4wByOZ6y82 .venv/bin/modal run --detach --profile anniewang314 modal_app/sparsespec.py::sanity --run sparsespec-sanity-seed0-v2
```

App `ap-ckcVqnhmUKdDFWT9IXDZ27`, call `fc-01M8NEFTBKEFY758RNXEZDAP4Z`.
One pinned H100 80 GB, 64 GiB host RAM, no retries. Same checkpoint 0, first
seed-0 training batch, 16 prompts × eight responses, pure T=1 and 16,384-token
cap. Prompt fingerprint `28301ff68204e563` matches vLLM exactly.

| Quantity | Corrected SparseSpec | Earlier SparseSpec | vLLM first batch |
| --- | ---: | ---: | ---: |
| Correct answers | 95/128 (74.21875%) | 97/128 (75.78125%) | 97/128 (75.78125%) |
| Mean response tokens | 6,581.516 | 6,841.742 | 6,920.148 |
| Capped responses | 13/128 (10.15625%) | 14/128 (10.9375%) | 12/128 (9.375%) |
| Output tokens | 842,434 | 875,743 | 885,779 |
| Rollout seconds | 1,124.981 | 1,664.847 | 210.839 |

The corrected batch took **18.75 minutes**, about nine minutes less than the
earlier 27.75-minute sanity. This is an observed sanity comparison, not a
controlled estimate of isolated fix speedup: the generated responses, lengths,
acceptance trajectories and runtime conditions differ. It also remains much
slower than vLLM under different execution/memory settings. The direct profile
comparison in `sparsespec-profile-v{1,2}` isolates the host-free path and shows
that its repeated linear scan cost is removed.

## Checks and interpretation

All 128 responses pass prompt-major identity/index, vocabulary/length and EOS/
cap rules: 115 EOS stops and 13 exact-cap stops. The engine verified every KV
page and host-free flag recovered. All 842,434 saved output IDs match the
71,079 shared-schema log records exactly. Draft counts are
714,760 accepted / 1,022,787 proposed = **69.8836%**. The denominator includes
all verified proposals, even any beyond a later EOS or cap.

There were 12 speculative restorations, moving 67,253 pages in each direction,
with peak 19 live requests. Allocated GPU/host KV remained 14/21 GiB. Sampled
peak device use was 22.463 GiB; summed parent/child RSS peak was 61.408 GiB
(may double-count shared pages; not a cgroup-memory peak). Graphs and prefix
caching remain off. Conservative full-cap reservations still limit concurrency.

Complete sample-0 previews from all 16 prompts read as recognizable mathematical
reasoning, with ordinary wrong answers and capped unsuccessful attempts. For
example, the compound-interest and polynomial responses derive 300 and 18;
the diagram-distance response is wrong, and the floor-function/range attempts
can revisit approaches until cutoff. Correct final-answer rewards do not
certify intermediate reasoning.

The two-answer reward difference and one-answer truncation difference versus
vLLM are descriptive sanity results. This one training batch is not the
pre-registered held-out RQ4 equivalence experiment, an RQ2 checkpoint-drift
study, or an RQ1 production benchmark. Numerical/probability validation,
software/memory accounting and production performance work remain separate.

Two independent reviewers subsequently reproduced the prompt/sample/token and
acceptance totals, checked raw stop/order/vocabulary rules and inspected
complementary complete-response previews. Both passed this bounded sanity.
The tessellation preview's rewarded answer still contains a questionable
hexagon argument; final-answer scoring is not proof verification.

Independent full-log interval analysis found **zero intervals over one second**
in the corrected run (maximum 0.742 s). The older run had **25**, totaling
452.623 s, with maximum 45.137 s. This confirms removal of the long stalls
in these logs while retaining the workload/measurement caveats above. Final
Modal checks confirmed the app stopped with zero tasks and no running containers.

## Files

- `meta.json`: unchanged remote report, settings/environment, structural checks,
  shared-harness summary and engine/cache counters. Its quality-review field
  describes the state before subsequent reading.
- `prompts.json`: ordered prompt IDs/token IDs and gold answers.
- `samples/train-step1.jsonl.gz`: every raw response ID and reward.
- `engine_logs/train-step1.jsonl.gz`: buffered shared-schema logs.
- `response_previews.json`: complete responses selected by prompt order, without
  filtering by reward.

JSONL gzip is deterministic level 9 with zero timestamp; all files are below
50 MB. Original v1 data remain preserved with their selected-cache limitation.
