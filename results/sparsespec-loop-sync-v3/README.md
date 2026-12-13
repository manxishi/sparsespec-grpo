# Shared GRPO-loop weight-sync test after speeding up checkpoint loading

Run 2026-11-30 UTC on `H100!:2`, same test as `results/sparsespec-loop-sync-v2/`.
**Passed:** in-place vs cold gap 0.0 (mean, median, max), visible change 0.339,
secondary checks pass. The cold engine now starts in 17 s (32 s before).
