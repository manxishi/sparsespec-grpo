# Controlled cache-capacity screening

Completed 2026-11-30 UTC from twice-reviewed code `a67ac3d`. This is a
fixed-duration diagnostic of B's adapter-4 engine, not a research benchmark
or a set of valid completed samples. Production defaults are unchanged.

```bash
SPARSESPEC_DIAGNOSTIC_IMAGE=im-3MJZuCCADcIv4wByOZ6y82 .venv/bin/modal run --detach --profile anniewang314 modal_app/sparsespec.py::capacity --run sparsespec-capacity-v1
```

App `ap-Cx1tR4f6VgnjufXaTxQ2uh`, call `fc-01M8NGADV9ZB12E3NTE1CJN33N`.
Four fresh engine workers ran serially in small–large–large–small order on
the same pinned H100/container, with four CPUs and 128 GiB requested host
RAM for both conditions. Each worker excluded 1,024 scheduler iterations,
measured approximately 240 seconds, then stopped and was discarded. A
360-second soft probe bound and 2,400-second Modal timeout limited spend;
the entire function took 20.09 minutes. There were no retries.

Inputs were the exact saved first training batch, fingerprint
`28301ff68204e563`, checkpoint `step-000`, seed 0, 16 prompts × eight responses,
T=1, top_p=1, top_k=-1 and a 16,384-token cap. No training updates occurred.

| Probe | KV capacity | Tokens/s | Time-weighted resident requests | Mean iteration ms | Mean GPU utilization % |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 131,072 | 784.845 | 18.252 | 17.087 | 30.281 |
| 2 | 245,760 | 1,500.596 | 36.632 | 17.376 | 35.458 |
| 3 | 245,760 | 1,502.789 | 36.947 | 17.672 | 34.595 |
| 4 | 131,072 | 780.451 | 18.165 | 17.117 | 30.334 |

Mean rates were **782.648 versus 1,501.693 tokens/s**, a **1.9187×** ratio.
Mean residency was 18.209 versus 36.790, with peak live requests 19 versus
37. More work was batched into similarly timed scheduler iterations.
Residency is sampled immediately after admission, before model execution;
pending/parked requests are not counted as resident. Utilization is NVML
device busy time, not compute occupancy or a trace-based bottleneck diagnosis.

The cache allocations were 14/21 GiB GPU/host at 131,072 pages and
26.25/39.375 GiB at 245,760. The latter remains below the existing sparse
metadata guard. Reported whole-probe device peaks were 21.65–21.86 versus
35.52–35.83 GiB; summed parent/child RSS peaks were 60.87–60.90 versus
92.89–92.91 GiB. These sampled peaks include warmup but exclude engine
construction. Shared pages can be counted repeatedly in summed RSS. Raw
memory samples were not saved, and cgroup memory fields were unavailable
(null); this does not measure physical/cgroup peaks or verify a hard limit.

## Interpretation and checks

Two independent reviewers recomputed all 55,461 raw iteration records and
the measured utilization windows. Counts, rates, acceptance, residency and
utilization reproduce the metadata; iteration indices/timestamps and capacity
checks passed. Every probe reached its intended measurement window. The
screening app stopped with zero tasks and an empty container list before
the complete-batch follow-up was launched.

The four prefixes end with 110/89/87/112 unfinished responses. Only probe 2
restored pages in its measurement run; interrupted parked requests are
expected and do not establish full-batch cleanup. Different capacities change
RNG trajectories, response lengths and context mixtures. Two repetitions per
condition do not establish a confidence interval or a general study speedup.
These partial responses are not quality/RQ2/RQ4 evidence. This experiment
supports a complete larger-cache sanity check before any broader adoption.
Final study memory accounting and software comparability remain undecided.

## Files

- `meta.json`: unchanged remote report, settings, environment and summaries.
- `iterations/probe*.jsonl.gz`: per-measured-iteration observations.
- `utilization/probe*.jsonl.gz`: whole-probe NVML samples; metadata summaries
  restrict these to each measured window.

All JSONL files use deterministic level-9 gzip with zero timestamp and are
below 50 MB. There are no completed per-sample outputs for this diagnostic.
