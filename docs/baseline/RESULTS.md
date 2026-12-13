# Results: vLLM baseline GRPO run

2026-11-28 · run `baseline-vllm-seed0`

- **Modal:** app `sparsespec-grpo-baseline`, Volume `grpo-baseline`, root `runs/baseline-vllm-seed0/`
- **Data:** everything below is committed to `results/baseline-vllm-seed0/` (`results/README.md`). The checkpoints are on the public HF repo `christykl/sparsespec-grpo-baseline`.
- **Code:** branch `baseline-grpo`, launched at commit `ea8e701`. vLLM 0.33.0, torch 2.14.0+cu130, transformers 5.20.2, 2× H100 80GB HBM3 (`H100!:2`).

## 1. Status

All 100 steps finished on 2026-11-28, between 01:44 and about 08:30 UTC. There were no crashes or resumes during the run.

- **Exports:** steps 0, 25, 50, 75 and 100, as HF bf16 with tokenizer, at `exports/step_XXX/`.
- **Evals:** all 5 exports were evaluated.
- **Engine logs:** 100 JSONL files at `engine_logs/step_XXXX.jsonl`, also uploaded to W&B as artifact `engine-logs-baseline-vllm-seed0`.
- **Drift measure:** done for all exports (`drift/drift_summary.json`).

## 2. Evals

Sampling: T=0.6, top_p=0.95, top_k=20, max 16,384 tokens.

| Step | MATH-500 pass@1 | MATH-500 truncated | MATH-500 mean length | AIME24 avg@8 | AIME24 truncated |
| --- | --- | --- | --- | --- | --- |
| 0 | 86.2% | 7.2% | 5,406 | 34.2% | 53.3% |
| 25 | 88.8% | 6.6% | 5,355 | 33.3% | 56.2% |
| 50 | 87.8% | 6.6% | 5,281 | 36.2% | 52.1% |
| 75 | 88.0% | 6.2% | 5,235 | 37.1% | 55.4% |
| 100 | **89.0%** | **5.2%** | **5,071** | **39.2%** | **43.3%** |

- **MATH-500 gained 2.8 points**, and much of that comes from fewer truncations (7.2% → 5.2%).
- **AIME24 gained 5 points.** It's noisy (30 problems × 8 samples, about ±3 points), but the trend is consistent from step 50 on, and AIME truncation fell from 53% to 43%.
- Both point to the effect we expected: the 16K cap makes "finish within budget" the main learning signal.

## 3. Policy drift

KL(π₀ ‖ π_k), estimated as NLL_k − NLL_0 on 200 fixed step-0 samples (1.13M tokens) from held-out RQ4 prompts at T=1.0.

| Step | KL per token | KL per sequence, mean (median) |
| --- | --- | --- |
| 25 | 0.00073 | 4.2 (3.5) nats |
| 50 | 0.00101 | 5.7 (4.7) |
| 75 | 0.00126 | 7.2 (5.7) |
| 100 | 0.00175 | 9.9 (7.2) |

Drift grows steadily and doesn't level off, so the step-0, 50 and 100 checkpoints are progressively different policies. For RQ2, report acceptance against this drift. A flat acceptance curve then means acceptance holds up as the policy drifts, not that the model didn't change.

## 4. Training dynamics

Means over 10-step blocks:

| Steps | Reward | Groups with all-equal rewards | Mean length | Truncated | Entropy | Step time |
| --- | --- | --- | --- | --- | --- | --- |
| 1–10 | 0.844 | 74% | 6,296 | 10.2% | 0.242 | 254 s |
| 11–20 | 0.824 | 81% | 6,461 | 11.3% | 0.246 | 255 s |
| 21–30 | 0.852 | 77% | 6,344 | 8.0% | 0.246 | 249 s |
| 31–40 | 0.866 | 84% | 5,940 | 6.7% | 0.240 | 224 s |
| 41–50 | 0.847 | 78% | 6,313 | 8.4% | 0.235 | 244 s |
| 51–60 | 0.827 | 73% | 6,277 | 6.9% | 0.237 | 242 s |
| 61–70 | 0.875 | 77% | 6,162 | 7.0% | 0.243 | 234 s |
| 71–80 | 0.875 | 83% | 5,834 | 6.6% | 0.248 | 222 s |
| 81–90 | 0.866 | 80% | 6,265 | 8.6% | 0.239 | 241 s |
| 91–100 | 0.859 | 76% | 6,007 | 7.8% | 0.244 | 231 s |

- **Training reward is dominated by which prompts land in each batch:** each step draws 16 fresh prompts. Use the fixed-prompt evals and the drift measure to judge learning, not this curve.
- **The learning signal is sparse.** On average 78% of groups had all-equal rewards, mostly all correct, so about 28 of the 128 sequences per step got gradient. One step had none, and so made no update.
- **Training was stable throughout.** Entropy stayed at 0.24 ± 0.01, the grad norm averaged 0.16, and the trainer's per-token NLL matched entropy (0.243 vs 0.242). That match is expected for on-policy samples at T=1.
- **The vLLM-vs-trainer logprob gap** (`train/vllm_logprob_gap`) held at **0.012 per token** for the whole run. This is the baseline engine-vs-trainer mismatch for RQ4.

## 5. Step-time breakdown (means over the run)

| Component | Mean | Notes |
| --- | --- | --- |
| **Rollout** | **192 s** (80% of a step) | min 116 s, max 296 s |
| · full-batch phase (≥ 25% of sequences active) | 110 s | ~6,400 tok/s |
| · tail phase (< 25% active) | 82 s | ~1,600 tok/s, **11 ms per decode step** |
| Train forward/backward | 35 s | ~28 sequences backward, the rest forward-only for NLL and entropy; trainer peak 34.6 GB |
| Weight sync (bf16 export + in-place reload + prefix-cache reset) | 3.3 s | |
| Reward | 0.3 s | |
| Other (logging, engine-log writes, checkpoint save every 10 steps of ~91 s) | 9.4 s | |
| **Total step** | **240 s** | 100 steps ≈ 6.6 h of step time |

The rollout tail takes 43% of rollout time but produces only a small share of the tokens, since it runs at a quarter of the full-batch throughput. We expected this memory-bound phase to be where speculation helps most (RQ1).

> **Update 2026-12-01:** that expectation did not hold. SparseSpec sped up both phases about equally (RQ3, steps 1–30: full-batch 1.30×, tail 1.35×), and the full-batch phase saved more seconds per step (28 s vs 21 s). The gain grows with response length and with batch size, not with the tail's share; at small batches SparseSpec is slower than vLLM. See the report (RQ1, RQ3).

In the late steps the tail's share grew: at step 90 it was 68% of a 116 s rollout. That happened when typical responses got shorter while a few still ran to 16K.

## 6. Cost

| | Estimate (approved) | Phase 8 projection | **Actual** |
| --- | --- | --- | --- |
| Total Modal (smoke tests + run + evals + drift) | $227 (range $113–$296) | ~$103 | **$99.09** (Modal billing API, all hours through 09:00 UTC) |
| Fireworks pilot | $50–70 planned | — | ~$4–5 (Phase 2 only; Phase 3 was impossible) |

- **Modal came in well under the approved estimate.** Two reasons:
  - Responses were shorter on bf16 vLLM than on Fireworks' FP8 serving: 6.2K vs 9.0K tokens mean, 8% vs 30% truncated.
  - Decode cost grows with the square of length, so shorter responses cut rollout time by more than proportionally.
- **It came in somewhat above the Phase 8 projection.** The likely cause is CPU and memory pricing: the training container requested 16 CPUs and 192 GB of RAM, and I assumed about $0.90/hr for those, which was probably too low. 192 GB is probably more than needed. Container RAM wasn't measured, but loading the resume checkpoint to CPU takes about 20 GB, so peak use is likely 30–40 GB. Before reducing the request for the SparseSpec arm, check the memory graph on the Modal dashboard; 64–96 GB is likely safe.
- The authoritative per-resource split is on the Modal dashboard; the billing API used here only reports totals.

## 7. Surprises and deviations from the plan

1. **The Fireworks Phase 3 pilot couldn't run.** Fireworks has no training shape for Qwen3-1.7B, and managed RFT has been removed. The learning-rate check moved into the real run: we reviewed the step-25 eval at step 30 and kept lr 1e-6.
2. **The weight-sync check changed.** The plan's check (vLLM vs trainer within 0.02) can't pass even with no sync involved: base vLLM and the base trainer already differ by about 0.026, from bf16 vs fp32-master numerics. It was replaced by in-place reload vs cold-start engine, which matched to **exactly 0.0**.
3. **Fireworks lengths overstated Modal's.** The pilot used FP8 serving and saw 9.0K mean length and 30% truncation. Modal bf16 vLLM saw 6.2K and 8%.
4. **vLLM sampling is reproducible for a fixed seed.** The run's step 1 matched the Phase 8 smoke test's step 1 exactly. For the RQ4 noise floor, the vLLM-vs-vLLM comparison needs different engine seeds.
5. **Operational bugs found and fixed during the smoke tests:**
   - The engine worker process kept crashed containers alive; fixed with an exit hook.
   - Resume failed on the RNG state, because the checkpoint was loaded to the GPU instead of the CPU.
   - `wandb.util.generate_id` was removed in wandb 0.31.
   - Finished one-off GPU containers sat idle and billing; fixed with a 2-second scale-down window.
   - The FlashInfer JIT build cost minutes on every new container; fixed by baking prebuilt kernels into the image.
