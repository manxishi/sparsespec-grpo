# Upstream SparseSpec reference speed on the step-1 batch

Run 2026-11-30 UTC from `1b4c0b0` on one `H100!` (8 CPUs, 208 GiB host RAM
requested), app `ap-1vuIEI1x5CardTWXXNR8ZW`, image `im-3MJZuCCADcIv4wByOZ6y82`.
Runner: `ssgrpo/engine/sparsespec_upstream_reference.py`, reviewed by two agents
before launch.

```bash
SPARSESPEC_DIAGNOSTIC_IMAGE=im-3MJZuCCADcIv4wByOZ6y82 .venv/bin/modal run --detach --profile anniewang314 modal_app/sparsespec.py::upstream_reference --run sparsespec-upstream-ref-v1
```

**Question:** B's adapter generates the first training batch at 749 tokens/s,
against vLLM's 4,201. Is that SparseSpec, or the way the adapter drives it?

**Method:** call the SparseSpec authors' own entry point
(`serve.run.run_inference`, pinned commit `5c9616c`) on the same 16 prompts × 8
samples (prompt fingerprint `28301ff68204e563`), T=1.0, 16,384-token cap, with
the settings their scripts use: `PYTHONOPTIMIZE=1`, KV pool = 0.88 of the GPU,
offloading admission, `max_batch_size=128`, draft length 8, sparsity 0.05,
minimum draft budget 128. Four arms, each in a fresh process.

| Arm | Speculation | CUDA graphs | Async CPU | Rollout s | Tokens/s | ms per iteration | GPU busy | Correct | Mean length | At cap |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pillar-graph-async` (upstream's recommended) | on | on | on | 150.5 | 5,632 | 6.2 | 96% | 97/128 | 6,624 | 13 |
| `full-graph-async` | off | on | on | 214.7 | 4,017 | 13.1 | 99% | 94/128 | 6,738 | 10 |
| `pillar-graph-sync` | on | on | off | 205.0 | 4,085 | 9.3 | 70% | 98/128 | 6,541 | 12 |
| `pillar-eager-sync` (the adapter's mode) | on | off | off | 345.1 | 2,440 | 15.7 | 46% | 98/128 | 6,579 | 14 |
| vLLM (`results/rq1-vllm/`, `train-step1`) | – | on | – | 210.8 | 4,201 | 12.9 | – | 97/128 | 6,920 | 12 |
| B's adapter (`results/sparsespec-sanity-seed0-v2/`) | on | off | off | 1,125.0 | 749 | 15.8 | – | 95/128 | 6,582 | 13 |

Tokens/s counts each response up to its first EOS and at most 16,384 tokens (the
study's rule), over the time inside the scheduler's `run`. Draft acceptance is
70.0–70.3% in the three speculative arms.

**What it shows**

- Upstream SparseSpec at its recommended settings is **1.34× vLLM's throughput**
  on this batch (1.40× shorter rollout). The slowdown is in the adapter.
- Speculation on vs off inside upstream's engine: **1.40×** (5,632 vs 4,017).
  Upstream without speculation is about level with vLLM (0.96×).
- Each setting matters: CUDA graphs take 2,440 → 4,085 tokens/s and async CPU
  scheduling takes 4,085 → 5,632. Without async, SparseSpec only matches vLLM.
- All four arms ran all 128 requests at once and never offloaded to host memory.
  The adapter runs at most 19 at once.
- Memory: 76–79 GiB peak on the GPU (vLLM: 71.9 GiB) and 160 GiB summed host
  RSS, of which about 100 GiB is the pinned offload pool that this batch never
  used (vLLM host peak: 14.6 GiB). RSS may double-count shared pages.

**Limits.** One run per arm and different sampled trajectories, so differences of
a few percent are not meaningful. These are not research samples: upstream
hardcodes seed 330, deletes the final EOS in speculative mode (115 or so
responses per arm; rewards treat those as finished) and can overshoot the cap by
a few tokens (56–73 tokens per arm, trimmed here). One compatibility shim was
needed: with transformers 5 upstream's repo-id config path fails, so the runner
reads the repo's raw `config.json`. Scheduling code is unmodified.

Files: `meta.json` (all numbers), per arm `rows.json.gz` (per iteration:
time, resident requests, parked requests, tokens, accepted, drafted),
`outputs.json.gz` (raw token ids), `utilization.json.gz`, `upstream.log.gz`.
