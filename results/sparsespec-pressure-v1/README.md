# Bounded cache-pressure smoke

**Passed** on one H100 with reviewed commit `a8278c6`, adapter 2, and baked
dependency image `im-3MJZuCCADcIv4wByOZ6y82` plus the current source mount.
Every code change was reviewed independently by two agents before execution.

```bash
SPARSESPEC_DIAGNOSTIC_IMAGE=im-3MJZuCCADcIv4wByOZ6y82 .venv/bin/modal run --detach --profile anniewang314 modal_app/sparsespec.py::pressure --run sparsespec-pressure-v1
```

Modal app: https://modal.com/apps/anniewang314/main/ap-jL3cjq67fy4TDzsuyAOsZ5

Each mode used 512 GPU KV pages, 768 host pages, prefill chunks of 16, four
requested responses and T=1. Two profiles forced distinct paths:

- **Prefill:** two held-out prompts padded inside the user message to 352 tokens,
  two samples each, 128-token output cap. This forced partial NORMAL prefill
  parking and restoration.
- **Decode:** the two original held-out prompts, two samples each, 384-token cap.
  This forced speculative-state cache movement in sparse and streaming modes.

| Mode | Profile | Pages offloaded / restored | NORMAL restores | Speculative restores |
| --- | --- | ---: | ---: | ---: |
| Sparse | Prefill | 432 / 432 | 3 | 0 |
| Sparse | Decode | 825 / 825 | 0 | 4 |
| Full | Prefill | 432 / 432 | 3 | 0 |
| Full | Decode | 641 / 641 | 3 | 0 |
| Streaming | Prefill | 432 / 432 | 3 | 0 |
| Streaming | Decode | 683 / 683 | 0 | 4 |

Every scenario produced all four responses and recovered all GPU/host KV pages.
Peak admitted live requests were two, reflecting the conservative full-cap
reservation policy. Samples and engine logs are saved separately for each
mode/profile; gzip files are the unmodified deterministic remote outputs.

Before generation in every mode, seven actual random bf16 KV pages were
offloaded and restored through deliberately fragmented CPU page-ID runs.
Restored bytes matched exactly, with all pages recovered. This direct byte
comparison uses FullCachePtr storage; speculative selection conversion is
exercised by generation and movement counters, rather than independently proven
equivalent by this smoke.

These are small-cache diagnostic outputs. Their timings, short capped samples
and padded prompts must not be used for RQ1, RQ2 or RQ4 conclusions. The local
HF-bf16 diagnostic remains unmet, the full 16×8 sanity check and training-loop
sync test remain pending, and no equivalence/performance claim follows here.
Post-run app/container checks found zero tasks and no running containers.
