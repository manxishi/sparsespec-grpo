# RQ3 SparseSpec training arm: 30 GRPO steps

Run 2026-11-30/12-01 UTC from `48ad660` on `H100!:2` (engine on GPU 0, trainer
on GPU 1), app `ap-JyfiH70rlAqTIWOfAnwmoy`. A's unchanged `run_grpo`, seed 0,
the baseline's prompt order and training settings, `SparseSpecEngine` at its
defaults with `max_num_seqs=128` and in-place weight sync. No exports, no W&B.
Pairs with steps 1–30 of `results/baseline-vllm-seed0/`. A does the RQ3 analysis;
the table below is a preview.

```bash
SPARSESPEC_DIAGNOSTIC_IMAGE=im-3MJZuCCADcIv4wByOZ6y82 .venv/bin/modal run --detach --profile anniewang314 modal_app/sparsespec.py::train --run sparsespec-seed0 --steps 30
```

| Mean over 30 steps | SparseSpec | vLLM baseline | Baseline ÷ SparseSpec |
| --- | ---: | ---: | ---: |
| Rollout (s) | 152.6 | 201.8 | 1.32 |
| – full-batch phase (s) | 92.4 | 120.4 | 1.30 |
| – tail phase (s) | 60.2 | 81.4 | 1.35 |
| Weight sync, including the trainer's export (s) | 4.9 | 3.3 | 0.68 |
| Trainer forward and backward (s) | 34.7 | 37.4 | 1.08 |
| Other (s) | 16.1 | 9.9 | 0.62 |
| **Whole step (s)** | **208.9** | **253.0** | **1.21** |
| Reward | 0.833 | 0.840 | – |
| Mean response length (tokens) | 6,316 | 6,367 | – |
| Responses at the 16K cap | 9.9% | 9.8% | – |
| Trainer NLL per token | 0.248 | 0.246 | – |

- **Totals:** 104.5 min of step time against the baseline's 126.5 min for the
  same 30 batches.
- **Step by step** the rollout ratio ranges from 0.94 to 1.56 (median 1.33) and
  the whole-step ratio from 0.94 to 1.45 (median 1.22). Geometric means with a
  95% interval over the 30 steps: rollout 1.30 (1.25–1.36), whole step 1.21
  (1.16–1.26). Consecutive steps are close to independent (lag-1
  autocorrelation 0.02 and 0.12), but this is one run per arm. Steps are paired
  by prompt batch, not by sample: the two engines draw different samples at
  every step, and from step 2 on the policies differ too. The pairing shows in
  the data (per-step correlation between arms: 0.93 for reward, 0.98 for
  length).
- **Why the whole step gains less than the rollout.** Rollout is 80% of a
  baseline step. The rest does not speed up: weight sync is 1.6 s slower here,
  and "other" is dominated by saving resume state at steps 10, 20 and 30, which
  took 128–135 s here against 80–86 s in the baseline. Leaving those three steps
  out, the whole-step ratio is 1.24. Counting only rollout, reward, trainer,
  optimizer and sync it is 1.26. So 1.21 is the conservative figure.
- **Training followed the baseline.** Paired differences, SparseSpec minus
  baseline, with 95% intervals: reward −0.007 (−0.017 to +0.003), length −51
  tokens (−128 to +26), truncation +0.001 (−0.007 to +0.009). Trainer NLL is
  0.0026 higher (+0.0011 to +0.0041) and the gap grows slightly with step; it is
  small against the step-to-step spread of 0.016, and NLL minus entropy is the
  same in both arms. Step 12 made no update in this arm (every group's rewards
  were all equal).
- **Draft acceptance** per step: 0.70–0.77, mean 0.73. No scheduler iteration
  took longer than 0.43 s in any rollout (baseline: up to 1.14 s).

**The run restarted once.** The first container completed 5 steps. In step 6 it
finished the rollout, reward scoring, the trainer update, the export and the
engine's weight load, all at normal speed; then the step's log write and Volume
commit never returned. Its heartbeats to the Modal worker had begun failing
about 20 s after the rollout ended, and five minutes later Modal reported
"Worker disappeared, in-progress inputs will be re-scheduled". There is no error
from the engine or trainer, and later steps as heavy as step 6 (16, 30) passed
the same stage, so the likely cause is the Modal worker; a job-side cause is not
excluded, because the run logged no host-memory telemetry. Resume state is
saved every 10 steps, so the automatic retry started again from step 1 and ran
all 30 steps without incident. `metrics.jsonl` and
`engine_logs/` are entirely from the second attempt. The first attempt's 5 rows,
recovered from the app log, are in `attempt1_metrics.jsonl` for reference; its
step times (198–246 s) are in line with the second attempt's.

**To keep in mind when comparing:** the trainer here runs torch 2.8.0+cu128, the
baseline 2.14.0+cu130. `time/sync_s` is the trainer's export plus the engine's
load; log timestamps suggest the export takes about 4 s and the engine's load
about 1 s here, so the 1.6 s gap to the baseline is probably on the export side
(torch version or host), not the engine. "Other" on ordinary steps is about
1.5 s larger here, partly because B's wrapper commits two Modal Volumes per
step where the baseline commits one; that and the slower state saves are not
engine work. The baseline's "other" includes a W&B artifact upload on save
steps and its step-25 export, which this arm does not have; `train/vllm_logprob_gap` is NaN
because the engine returns no sampled log-probabilities; host memory is about
160 GiB for the engine's offload pool (the container requested 224 GiB).

Files: `metrics.jsonl`, `config.json`, `meta.json`,
`engine_logs/step_XXXX.jsonl.gz` (gzipped after download), `attempt1_metrics.jsonl`.
