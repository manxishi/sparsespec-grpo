# RQ3 smoke run: two GRPO steps with the SparseSpec engine

Run 2026-11-30 UTC from `3153787` on `H100!:2` (engine on GPU 0, trainer on
GPU 1), A's unchanged `run_grpo`, seed 0, same prompt order as the baseline,
`engine_kwargs={"max_num_seqs": 128, "weight_sync": "inplace"}`, no exports,
no W&B, no resume state. Not part of the 30-step arm.

| Step | | Reward | Mean length | At cap | Rollout s | Sync s | Step s | Trainer NLL |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | SparseSpec | 0.758 | 6,668 | 9.4% | 153.0 | 6.2 | 199.8 | 0.2859 |
| 1 | baseline | 0.758 | 6,920 | 9.4% | 216.8 | 6.3 | 270.3 | 0.2873 |
| 2 | SparseSpec | 0.719 | 8,208 | 18.0% | 175.7 | 6.6 | 254.3 | 0.2469 |
| 2 | baseline | 0.766 | 7,659 | 12.5% | 248.2 | 3.7 | 317.9 | 0.2404 |

- The whole loop works with this engine: rollout, reward, update, in-place
  weight sync from the trainer's export, next rollout.
- Rollouts are 1.42× and 1.41× shorter than the baseline's; whole steps 1.35×
  and 1.25×. Two steps only: the 30-step arm is the measurement.
- From step 2 on, samples differ between any two runs (the baseline's own rerun
  differed too), so step-2 reward and length are not expected to match.
- `train/vllm_logprob_gap` is NaN: the engine returns no sampled log-probabilities.
