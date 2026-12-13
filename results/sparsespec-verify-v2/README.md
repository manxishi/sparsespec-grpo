# VERIFY after genuine sparse drafting: corrected coverage

Completed from reviewed commit `c7a0815` on one H100 using dependency image
`im-3MJZuCCADcIv4wByOZ6y82` plus the current source mount. Two independent
agents reviewed the code before execution and checked the resulting coverage
evidence. The local suite passed 85 tests, with one skipped and five deselected.

```bash
SPARSESPEC_DIAGNOSTIC_IMAGE=im-3MJZuCCADcIv4wByOZ6y82 .venv/bin/modal run --detach --profile anniewang314 modal_app/sparsespec.py::verify --run sparsespec-verify-v2
```

Modal app: https://modal.com/apps/anniewang314/main/ap-KHzWANOFoT8JxPmFBk0xBu

## What changed

V1 selected only the first eight global VERIFY forwards. Its audited contexts
were 106–116 tokens, below the 128-token minimum draft budget; later sparse
drafting did not prove that the same request's next VERIFY had been audited.

The corrected collector tracks actual DRAFT cache loading by stable request ID.
When loaded positions are strictly fewer than the complete context, it records
evidence for that request's next VERIFY and consumes it at that VERIFY. Early
full-context rounds do not use the audit budget. Every selected request-round
must record both required attention layers; missing or incomplete coverage fails
the diagnostic. Native outputs and sampling settings are unchanged.

## Recorded evidence

- **8 selected and complete request-rounds**, spanning request IDs 0, 1, 2 and 3.
- Both layers **0 and 27** were checked in every round: **16 attention checks**.
- Every source DRAFT loaded **136 positions from a 141–151-position context**.
- Every audited VERIFY belongs to that same request and has a later model-forward
  index; its full context is **142–152 positions**.
- Audits occurred at global VERIFY rounds **17–24**, beyond V1's cutoff.
- Explicit fp32 causal attention on the same post-RoPE Q/K/V differed by
  **0.002502–0.003128 relative RMS** (about 0.25–0.31%). These are measurements,
  not new pass thresholds or a sampling-equivalence result.

The remaining direct reload checks completed: in-place versus cold gap 0.0,
visible update 0.049423, disk reload versus original gap 0.0, and a 32-token
post-reload response. The separate shared-loop acceptance result remains in
`results/sparsespec-loop-sync-v1/`.

`meta.json` and per-sample gzip are unmodified remote outputs. The downloaded
engine logs were compressed with `gzip -9 -n`. Final app/container checks found
the app stopped with zero tasks and no running containers.

## Limits

This closes the specific missing-coverage finding in short contexts with mild
sparsity. It does not establish long-context or post-offload target-probability
correctness, end-to-end rejection-sampling equivalence, performance, or the
full 128-response sanity batch. The legacy stock-HF diagnostic and shared
experimental settings remain unchanged. These are smoke outputs, not RQ data.
