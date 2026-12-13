# Matched-reference diagnostic, first attempt

Run from reviewed commit `456218a`, one H100, dependency image
`im-3MJZuCCADcIv4wByOZ6y82` with current source mounted:

```bash
SPARSESPEC_DIAGNOSTIC_IMAGE=im-3MJZuCCADcIv4wByOZ6y82 .venv/bin/modal run --detach --profile anniewang314 modal_app/sparsespec.py::matched --run sparsespec-matched-v1
```

Modal app: https://modal.com/apps/anniewang314/main/ap-lWavncy0XkvbhYwjzmEp5D

The remote `meta.json` is preserved unmodified. Its `completed` status means
execution finished; the stock-HF multi-chunk controls below are invalid.

The controlled HF model retained HF's decoder/residual/embedding/output graph
and independently loaded weights, with matched fused projections, normalization,
SiLU product, RoPE and full-attention primitives. It owned its dense KV storage
and chunk metadata, without using SparseSpec's Transformer or scheduler.

All four cases reproduced native layer outputs, full-vocabulary logits and
shifted target logprobs **exactly** with the matched primitive bundle. Cases:
the two short fixed-text inputs, and 529 scoring inputs from a frozen baseline
prefix with chunk sizes 256 and 16. The independent fp32 attention/RoPE audits
use the controlled trajectory's Q/K/V. This diagnoses arithmetic/model wiring;
shared kernels are not independently proven correct by exact agreement.

## Invalid stock-HF multi-chunk controls

This attempt passed `cache=` to stock HF. The pinned Transformers 5.20.2
[Qwen3 implementation](https://github.com/huggingface/transformers/blob/v5.20.2/src/transformers/models/qwen3/modeling_qwen3.py)
requires `past_key_values=`. The newer local Transformers implementation has a
different explicit parameter. The ignored keyword meant stock HF did not reuse
the supplied cache between chunks. The resulting long-sequence stock metrics
must not be used or attributed to rounding. Single-chunk stock comparisons and
the independently owned controlled caches are unaffected.

A corrected run must select the actual explicit forward parameter and verify
every layer's cache length after every stock chunk. No production engine or
validation threshold was changed. Post-run checks found no running containers.
