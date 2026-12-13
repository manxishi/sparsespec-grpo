# Fixed-text numerical diagnostic

Completed on one H100 using reviewed commit `f7856e0` and baked image
`im-3MJZuCCADcIv4wByOZ6y82`. No samples were generated. This is diagnostic
evidence, not wrapper acceptance or RQ4 equivalence evidence.

Command:

```bash
SPARSESPEC_DIAGNOSTIC_IMAGE=im-3MJZuCCADcIv4wByOZ6y82 .venv/bin/modal run --detach --profile anniewang314 modal_app/sparsespec.py::numerics --run sparsespec-numerics-v1
```

Modal app: https://modal.com/apps/anniewang314/main/ap-A3CsFO3hfYu9JbCFh9Ir8o

The unmodified `meta.json` records checkpoint, exact token sequences, runtime
versions, HF model-source hash, effective engine settings and all measurements.
Every native state tensor matched its HF counterpart exactly (227 tensors after
QKV and gate/up fusion). Embeddings also matched exactly.

Mean absolute target logprob differences, nats/token:

| Reference | algebra/1018 | algebra/1027 |
| --- | ---: | ---: |
| HF bf16 eager | 0.04304 | 0.04836 |
| HF bf16 SDPA | 0.03727 | 0.03597 |
| HF SDPA with single-rounding arithmetic controls | 0.03359 | 0.03167 |
| HF fp32 eager, TF32 disabled | 0.02977 | 0.02691 |

Same-input operator replay confirms that FlashInfer norm and SiLU-product
rounding differs from HF's intermediate bf16 rounding. The single-rounding
PyTorch controls match those local operators closely, but the full-model gap
remains. The labels containing `fused` describe arithmetic controls rather than
exact replicas of FlashInfer kernels. Fused/separate GEMM shapes and different
attention kernels remain possible contributors; these results do not prove
that every residual difference is numerical.

Changing native scoring chunks from 256 to 16 changed target logprobs by
0.02917 mean absolute on the first sequence. Disabling reduced-precision bf16
GEMM reductions changed nothing in that control. No production implementation
or threshold was changed. The original 0.03 HF-bf16 diagnostic remains unmet.

Next checks must exercise actual VERIFY attention and its causal mask on the
same Q/K/V inputs, then weight reload and cache-pressure behavior. Post-run
checks found the app stopped with zero tasks and no running containers.
