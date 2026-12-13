# Shared GRPO-loop weight-sync test at the adapter-5 defaults

Run 2026-11-30 UTC from `ea30c9e`, app `ap-9tH09BZTgdMh5QF1hg5hJI`, `H100!:2`,
1.8 min. Unchanged `LoopConfig(sync_test=True)` (`ssgrpo/grpo_loop.py`), engine
with CUDA graphs and async scheduling on and `weight_sync="inplace"`, which now
keeps the pool and its graphs.

In-place vs cold: mean, median and max gap **0.0** over 691 positions; visible
change 0.338; secondary checks pass. Zero GRPO rollout steps. This test scores
through the eager path; the graph path is covered by
`results/sparsespec-graph-sync-v2/` and `results/sparsespec-fastmode-v2/`.
