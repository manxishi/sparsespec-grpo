# Graph weight-sync check after speeding up checkpoint loading

Run 2026-11-30 UTC from the commit that skips random initialisation in the
checkpoint loader. Same check as `results/sparsespec-graph-sync-v2/`; status
**passed** with identical gaps (graph vs cold graph 0.0, eager vs cold eager 0.0).
The engine's in-place weight load now takes **2.8 s** (19.0 s in v2). In the training loop a whole sync, which also includes the trainer's export, averaged 4.9 s over 30 steps against vLLM's 3.3 s (`results/sparsespec-seed0/`).
