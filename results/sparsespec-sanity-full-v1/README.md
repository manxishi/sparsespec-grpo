# Speculation-off control: B's adapter with `kv_cache="full"` on the step-1 batch

Run 2026-11-30 UTC from `1b4c0b0`, app `ap-qbmQLcC1k15m1FIHOhMrtT`, image
`im-3MJZuCCADcIv4wByOZ6y82`. Same function resources (one `H100!`, 4 CPUs,
64 GiB host RAM), prompts (fingerprint `28301ff68204e563`), checkpoint 0,
seed 0, 16 prompts × 8, T=1.0, 16,384-token cap and engine defaults as
`results/sparsespec-sanity-seed0-v2/`. The only change is `kv_cache="full"`:
plain decoding, no drafting. Reviewed by two agents before launch.

```bash
SPARSESPEC_DIAGNOSTIC_IMAGE=im-3MJZuCCADcIv4wByOZ6y82 .venv/bin/modal run --detach --profile anniewang314 modal_app/sparsespec.py::full_sanity --run sparsespec-sanity-full-v1
```

| Same adapter, same settings | Rollout s | Tokens/s | Iterations | ms per iteration | Correct | Mean length | At cap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Speculation on (`sparsespec-sanity-seed0-v2`) | 1,125.0 | 749 | 71,079 | 15.8 | 95/128 | 6,582 | 13 |
| Speculation off (this run) | 678.2 | 1,252 | 55,192 | 12.3 | 93/128 | 6,635 | 13 |

All 128 responses pass the order, EOS and cap checks; 849,306 saved tokens match
the engine log; no drafts were logged; all KV pages were recovered. Peak live
requests was 19 in both runs.

**What it shows.** In the adapter as it stood (eager, synchronous, at most 19
requests at once), speculation is a net loss: 0.60× the throughput of plain
decoding. A speculative request needs about 9 iterations to emit 6.6 tokens, and
each iteration is also slower. Upstream's own engine at 128 concurrent requests
shows the opposite (1.40× from speculation, `results/sparsespec-upstream-ref-v1/`).
Speculation pays off only once many long sequences compete for memory
bandwidth, which the adapter's low concurrency never reaches.

**Limits.** One run per arm with different sampled trajectories. This is a
diagnostic of the old adapter settings, not an RQ1 result.
