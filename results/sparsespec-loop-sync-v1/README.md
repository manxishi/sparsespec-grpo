# Shared GRPO-loop weight-sync validation

**Passed** from reviewed commit `370131c` on **2× H100 80 GB**, with a 900-second
timeout, no retries, and image `im-3MJZuCCADcIv4wByOZ6y82` plus the current
source mount. Both independent code reviews preceded execution.

```bash
SPARSESPEC_DIAGNOSTIC_IMAGE=im-3MJZuCCADcIv4wByOZ6y82 .venv/bin/modal run --detach --profile anniewang314 modal_app/sparsespec.py::loop_sync --run sparsespec-loop-sync-v1
```

Modal app: https://modal.com/apps/anniewang314/main/ap-x8IpKzdRuO4h36MvqJ2kjH

This invokes the unchanged shared `run_grpo` with `LoopConfig(sync_test=True)`.
The rollout worker uses GPU 0; the fp32 trainer and the cold reference worker
use GPU 1. Training settings specify zero GRPO rollout steps, no run checkpoint
exports, and no resume-state saves. The existing test performs one artificial
large update, exports temporary bf16 weights under `/tmp/sync`, reloads the
running engine in place, then compares it with a fresh engine on the same export.
This is not the RQ3 training arm or a timing benchmark.

The shared primary thresholds are unchanged:

| Measurement | Result | Required |
| --- | ---: | ---: |
| In-place versus cold mean absolute logprob difference | **0.0** | < 0.001 |
| Visible update, mean absolute logprob change | **0.340401** | > 0.01 |

The test scored 691 positions. Secondary diagnostics passed too: engine versus
fp32 trainer mean gap went from 0.030162 before the update to 0.023115 after it.
The raw shared result retains its historical `vllm` field names, but the engine
in this run is SparseSpec. `meta.json`, `config.json` and `sync_test.json` are
unmodified remote outputs; the config records both GPUs and actual library
versions. No rollout samples or model weights are committed here.

The result validates this weight-sync integration. It does not establish the
128-response sanity batch, statistical equivalence, study-scale memory behavior
or comparable trainer timings across the different software stacks.

Post-run checks confirmed the app stopped with zero tasks and no running
containers; both H100s were released.
