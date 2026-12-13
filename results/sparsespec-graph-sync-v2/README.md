# Captured CUDA graphs follow an in-place weight sync of every tensor

Run 2026-11-30 UTC from `7da521e`, one `H100!`, 1.5 min. No sampling: one prefill
forward of the same tokens through a captured graph and through the eager runner
(`probe_graph_and_eager`), before an in-place sync from step 0 to step 100, after
it, and on a cold step-100 engine. Metric: mean absolute gap in next-token
log-probability; thresholds are the team's weight-sync ones (< 1e-3 match,
> 1e-2 visible change). Status: **passed**.

| Probe tokens (graph size) | Graph vs cold graph | Eager vs cold eager | Change through graph | Graph vs eager | Graph vs fp32 | Eager vs fp32 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 (8) | 0.0 | 0.0 | 0.029 | 0.0 | 0.107 | 0.107 |
| 8 (8) | 0.0 | 0.0 | 0.031 | 0.0 | 0.100 | 0.100 |
| 20 (32) | 0.0 | 0.0 | 0.026 | 0.032 | 0.048 | 0.051 |
| 32 (32) | 0.0 | 0.0 | 0.051 | 0.0 | 0.051 | 0.051 |
| 60 (64) | 0.0 | 0.0 | 0.057 | 0.077 | 0.043 | 0.060 |
| 64 (64) | 0.0 | 0.0 | 0.041 | 0.0 | 0.036 | 0.036 |

- **Sync is exact.** After the in-place sync (19 s), each path is bit-identical
  to the same path on a cold engine, and the update is visible. The pool and
  graphs were kept, and a rollout after the sync ran entirely through graphs.
- **Graph vs eager.** Identical whenever the input is exactly a captured size.
  When a batch is padded up to a captured size they differ by 0.03–0.08, but the
  graph path is no further from a stock fp32 model than the eager path is (0.048
  vs 0.051; 0.043 vs 0.060). The gap is bf16 rounding from a different batch
  shape, the same size as the bf16-vs-fp32 gap every engine has. It is noise,
  not bias: the graph path is the closer of the two to fp32 at 10 of 19 and 28
  of 59 positions, including the two largest-gap positions. A reviewing agent
  traced upstream's source and found padded rows are never rotated, attended
  or written to KV; only GEMM row counts differ between the two paths.
- Whether rounding of this size shifts the sampled distribution is what RQ4 tests.
