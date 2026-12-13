# Matched-operator HF reference, corrected cache control

Completed from reviewed commit `0a63267` on one H100 using dependency image
`im-3MJZuCCADcIv4wByOZ6y82` plus the current source mount. No sampling or
production changes were made.

```bash
SPARSESPEC_DIAGNOSTIC_IMAGE=im-3MJZuCCADcIv4wByOZ6y82 .venv/bin/modal run --detach --profile anniewang314 modal_app/sparsespec.py::matched --run sparsespec-matched-v2
```

Modal app: https://modal.com/apps/anniewang314/main/ap-dsKDfs0CMSJm6htDND2YLF

## Result and interpretation

The HF model graph with the jointly matched primitive bundle reproduced
**every native layer output, full-vocabulary logit, and shifted target logprob
exactly** across all four cases. The shared primitive bundle consists of fused
QKV and gate/up GEMM shapes, normalization, fused SiLU product, persistent RoPE
and full-attention kernels. HF retained the decoder/residual/embedding/output
graph and its independently loaded weights. The reference owned its dense KV
storage, identity page table and absolute chunk positions; it did not reuse
SparseSpec's Transformer, scheduler or cache contents.

| Fixed case | Scoring positions | Chunk size | Stock-HF target-LP MAE | Matched target-LP MAE |
| --- | ---: | ---: | ---: | ---: |
| algebra/1018 diagnostic text | 116 | 256 | 0.043035 | 0.0 |
| algebra/1027 diagnostic text | 116 | 256 | 0.048362 | 0.0 |
| First 530 baseline token IDs | 529 | 256 | 0.022960 | 0.0 |
| Same baseline prefix | 529 | 16 | 0.022700 | 0.0 |

Thus the observed stock-HF gap is explained by the replacement arithmetic
bundle in these tested cases; no positive evidence of a model-wiring or dense
cache integration error was found in this path. This joint intervention does
not attribute the entire effect to one operation.

## Independent local checks

Each layer/chunk also compared the controlled trajectory's attention with
explicit fp32 causal GQA attention on the same post-RoPE Q/K/V. Across 1,092
comparisons, relative RMS differences ranged from 0.001274 to 0.003045. RoPE
was compared with independently calculated fp32 frequencies/rotations: maximum
relative RMS was 0.000326 for Q and 0.000209 for K. These are local numerical
measurements, not an end-to-end error bound. Substituting explicit fp32 attention
for the shared attention kernel produced nonzero accumulated logprob gaps,
also recorded in the raw output.

The standard HF comparison uses its real DynamicCache and the actual explicit
`past_key_values` parameter. Every layer's cumulative length is checked after
every chunk: 256/512/529 for the longer 256-size case, and 16-token increments
through 529 for the smaller-chunk case. This corrects v1's invalid stock-HF
multi-chunk controls, which remain preserved and labeled invalid.

## Limits

The legacy 0.03 stock-HF short-text diagnostic remains unmet. Neither it nor
the shared weight-sync/RQ4 criteria was relaxed. Exact reproduction with shared
kernels is not independent proof of those kernels, rejection-sampler
losslessness, arbitrary trajectories/checkpoints, multi-request decoding,
sampling equivalence or speedup. The independent local checks do not turn this
into an RQ4 experiment.

The unmodified `meta.json` records source hash, versions/backend settings, exact
inputs, weight identity, every layer/chunk audit, full-vocabulary logit gaps,
target logprobs and KL/TV at selected positions. Post-run checks found the app
stopped with zero tasks and no running containers.
