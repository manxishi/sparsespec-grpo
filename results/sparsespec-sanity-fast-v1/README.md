# Step-1 batch at the adapter's new default settings (adapter 5)

Run 2026-11-30 UTC from `ea30c9e`, app `ap-jeUC4ine6JuFwsCP4mYFg9`, image
`im-3MJZuCCADcIv4wByOZ6y82`, one `H100!`, 8 CPUs, 180 GiB host RAM requested.
C's unchanged harness; checkpoint 0, seed 0, 16 prompts × 8, T=1.0, 16,384-token
cap; prompt fingerprint `28301ff68204e563` (same as vLLM). Engine defaults: CUDA
graphs on, async CPU scheduling on, 524,288-token KV pool, no full-cap reservation.

```bash
SPARSESPEC_DIAGNOSTIC_IMAGE=im-3MJZuCCADcIv4wByOZ6y82 .venv/bin/modal run --detach --profile anniewang314 modal_app/sparsespec.py::fast_sanity --run sparsespec-sanity-fast-v1
```

| | Rollout s | Tokens/s | Full-batch tok/s | Tail tok/s | Correct | Mean length | At cap | GPU peak | Host RSS peak |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| vLLM (`results/rq1-vllm/`) | 210.8 | 4,201 | 5,812 | 1,724 | 97/128 | 6,920 | 12 | 71.9 GiB | 14.6 GiB |
| Adapter 4 (`sparsespec-sanity-seed0-v2`) | 1,125.0 | 749 | – | – | 95/128 | 6,582 | 13 | 22.5 GiB | 61.4 GiB |
| **Adapter 5 (this run)** | **151.3** | **5,638** | 7,330 | 2,304 | 98/128 | 6,662 | 13 | 67.4 GiB | 160.3 GiB |
| Upstream's own entry point (`sparsespec-upstream-ref-v1`) | 150.5 | 5,632 | – | – | 97/128 | 6,624 | 13 | 78.0 GiB | 160.0 GiB |

- **1.34× vLLM's throughput** (1.39× shorter rollout): 1.27× in the full-batch
  phase and 1.63× in the tail (fewer than 32 of 128 sequences unfinished).
- All 128 requests were resident at once; nothing was parked on the host.
  Every forward ran through a captured CUDA graph (2,211,369 input tokens,
  825,300 padded). 25,127 iterations at 6.0 ms. Draft acceptance 69.95%.
- All 128 responses pass the order, EOS and cap checks; 852,727 saved tokens
  match the engine log; all KV pages recovered.
- GPU peak is below vLLM's. Host RSS is not: upstream pins 1.5× the GPU pool in
  host RAM, rounded up to 128 GiB, and this batch never used it. RSS sums parent
  and child and may double-count shared pages.

One run, different sampled trajectories: treat ratios as provisional until the
RQ1 runs. Quality here is a sanity check, not the RQ4 equivalence test.
