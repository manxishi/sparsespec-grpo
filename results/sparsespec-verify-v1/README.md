# VERIFY attention and weight-reload diagnostic

**Coverage limitation found during review:** the 16 attention comparisons below
all used contexts of 106–116 tokens, below the 128-token minimum draft budget.
They therefore checked VERIFY while preceding drafting still used the full
context. Genuine sparse drafting occurred later in the run, outside the first
eight VERIFY forwards selected for inspection. The global sparse-draft counter
did not prove a subsequent audited VERIFY for that same request. Use
`results/sparsespec-verify-v2/` for the corrected same-request coverage check.
The original raw outputs and the valid reload measurements remain unchanged.

Completed on one H100 using reviewed commit `1f924af` and baked image
`im-3MJZuCCADcIv4wByOZ6y82`. Instrumented smoke outputs are not research data;
their timings include reference calculations and synchronization.

```bash
SPARSESPEC_DIAGNOSTIC_IMAGE=im-3MJZuCCADcIv4wByOZ6y82 .venv/bin/modal run --detach --profile anniewang314 modal_app/sparsespec.py::verify --run sparsespec-verify-v1
```

Modal app: https://modal.com/apps/anniewang314/main/ap-0SnVhNNYwBxFyrmdOuGRzd

The run generated four responses (two held-out prompts, two samples, T=1,
160-token cap). It exercised 79 forwards containing VERIFY requests and 504
draft-request instances with genuinely sparse KV loading. It recorded 571
accepted proposals out of 628 verified proposals. This acceptance measurement
is a short smoke check, not an RQ2 estimate.

For the first eight VERIFY forwards, first- and last-layer attention were
compared with an explicit fp32 reference using the same post-RoPE Q, complete
physical K/V page table, GQA head expansion and absolute-position causal mask.
All 16 comparisons had relative RMS difference between 0.001567 and 0.002403.
Removing the causal mask in a negative control produced much larger differences
(0.1220–0.3786 relative RMS). Native outputs were returned unchanged throughout.
This is evidence about the sampled attention calls, not proof of end-to-end
sampling equivalence or cache-pressure correctness.

Direct-engine reload smoke passed the unchanged shared numerical thresholds:

| Check | Mean absolute logprob difference |
| --- | ---: |
| In-place step-100 load vs cold step-100 engine | 0.0 |
| Step-0 vs step-100 visible update | 0.049423 |
| Disk reload of step 0 vs original scores | 0.0 |

A 32-token rollout after reload also completed. The eventual acceptance test
must still use `LoopConfig(sync_test=True)` on the training integration. The
separate HF-bf16 diagnostic remains unmet; no threshold was relaxed.

`meta.json` and the per-sample gzip are unmodified remote outputs. Engine logs
were downloaded unchanged and compressed with `gzip -9 -n`. Post-run app and
container checks found zero tasks and no running containers.
