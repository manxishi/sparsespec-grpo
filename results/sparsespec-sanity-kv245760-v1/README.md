# Complete larger-cache sanity

Completed 2026-11-30 UTC from twice-reviewed code `25147f7`. All 126 fast tests
passed before execution (one skipped, five slow tests deselected). This is a
complete first-training-batch sanity, not a research speed/equivalence result.
No training update occurred and production defaults remain unchanged.

```bash
SPARSESPEC_DIAGNOSTIC_IMAGE=im-3MJZuCCADcIv4wByOZ6y82 .venv/bin/modal run --detach --profile anniewang314 modal_app/sparsespec.py::capacity_sanity --run sparsespec-sanity-kv245760-v1
```

App `ap-VOSidHlcNDxyWVH6SurgGW`, call `fc-01M8NHGVQNZYE45ZCTTTXXP64B`.
One pinned H100 80 GB, four CPUs, 128 GiB requested host RAM, 2,400-second
hard timeout and no retries. Checkpoint 0, seed 0, first 16 training prompts
× eight responses, T=1, top_p=1, top_k=-1, full 16,384-token cap. Fingerprint
`28301ff68204e563` matches the saved small-cache and vLLM inputs exactly.
Only explicit engine capacity changes to 245,760 pages; the previous full
small-cache sanity requested 64 GiB host RAM and ran in a different container.

| Quantity | Larger cache | Corrected small-cache sanity | vLLM first batch |
| --- | ---: | ---: | ---: |
| Correct answers | 97/128 | 95/128 | 97/128 |
| Mean response tokens | 6,650.945 | 6,581.516 | 6,920.148 |
| Capped responses | 10/128 | 13/128 | 12/128 |
| Output tokens | 851,321 | 842,434 | 885,779 |
| Rollout seconds | 1,205.852 | 1,124.981 | 210.839 |
| Full-batch phase seconds | 788.275 | 851.062 | 127.766 |
| Tail phase seconds | 417.502 | 273.884 | 83.073 |
| Whole-rollout tokens/s | 705.991 | 748.843 | 4,201.218 |

The complete rollout took **20.10 minutes**, versus **18.75 minutes** for the
earlier corrected small-cache run. The full-batch phase was 62.787 seconds
shorter, but the tail was 143.618 seconds longer. Overall wall time was
80.871 seconds longer, including the small unlogged end overhead. Shared
`phase_split` uses unfinished requests, with tail below 32;
this is not a partition by resident requests. Different response trajectories,
container conditions and requested host memory prevent attributing the time
difference solely to capacity. Similar total lengths do not make execution
histories identical.

This follow-up does **not** reproduce the 1.919× early-window rate gain as a
whole-batch improvement. The ABBA screening controls host/container conditions
within that experiment, but it stops after four measured minutes. The complete
run includes later contexts, offload/restoration and the tail. A more detailed
comparison also finds slower iterations already in the early prefix: after
1,024 warmup iterations, the first approximately 240 seconds contain 228,256
tokens over 8,675 iterations (**950.997 tokens/s, 27.668 ms/iteration**), versus
about 1,502 tokens/s and 17.5 ms in the large-cache ABBA trials. The first two
5,000-iteration blocks average 27.75 and 27.80 ms, with similar latency through
most of the run. No iteration interval exceeds one second (maximum 0.947 s,
the initial interval). This is not solely a late-onset slowdown.

A runtime profile is needed to attribute the existing per-iteration latency
difference and subsequent tail cost; saved timestamps alone cannot identify
CPU versus GPU causes. The larger capacity is not
adopted as a production default.

## Checks

All 128 responses passed prompt-major identity/index, EOS/cap and length
checks: 118 EOS stops and ten exact-cap responses. All **851,321 output tokens**
reconcile with **44,029 shared-schema records**. Draft counts are
**722,200 accepted / 1,034,301 proposed = 69.8249%**; proposals beyond later
EOS/cap decisions remain included in that denominator.

Peak live requests were 37. The engine exercised 85 speculative restorations,
moving 99,528 pages in each direction, and verified that every KV page and
host-free flag was recovered. Allocated GPU/host KV was 26.25/39.375 GiB;
sampled peak device use was 35.838 GiB and summed parent/child host RSS was
93.143 GiB. Summed RSS can double-count shared pages and is not a cgroup peak.
Graphs, asynchronous scheduling and prefix caching remained disabled.

Two independent reviewers reproduced the raw token/log/acceptance and phase
totals, validated sample rules, and inspected complementary response previews.
They found recognizable mathematics, ordinary wrong answers and capped
unresolved reasoning, without obvious corruption/splicing. For example, the
geometric-series response derives 1/3, while a tessellation response gives
three instead of two and the diagram-distance response misuses coordinates.
Final-answer reward does not certify every intermediate argument. Both
reviewers passed this bounded sanity and rejected a whole-batch improvement
claim; the cause of the latency discrepancy remains unidentified.

The matching 97/128 reward count is descriptive sanity evidence; it does not
prove equivalent sampling distributions. These training-batch samples are not
the held-out RQ4 experiment or an RQ2 checkpoint-drift study. No research arm
was launched. Final Modal checks found the app stopped with zero tasks and
an empty container list.

## Files

- `meta.json`: unchanged remote report and shared-harness summaries. Its
  quality-review field describes the state before subsequent agent reading.
- `prompts.json`: ordered prompts, token IDs and gold answers.
- `samples/train-step1.jsonl.gz`: every response ID and reward.
- `engine_logs/train-step1.jsonl.gz`: shared-schema iteration records.
- `response_previews.json`: complete sample-0 responses for all prompts plus
  the longest response, selected without filtering by reward.

JSONL uses deterministic level-9 gzip with zero timestamp; every file is below
50 MB. Previous runs and raw metadata are preserved.
