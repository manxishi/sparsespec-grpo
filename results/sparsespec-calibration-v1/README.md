# Chunk localization and frozen-response calibration

Completed on one H100 using reviewed commit `68610ec` and baked image
`im-3MJZuCCADcIv4wByOZ6y82`. No samples or training updates were generated.

```bash
SPARSESPEC_DIAGNOSTIC_IMAGE=im-3MJZuCCADcIv4wByOZ6y82 .venv/bin/modal run --detach --profile anniewang314 modal_app/sparsespec.py::calibrate --run sparsespec-calibration-v1
```

Modal app: https://modal.com/apps/anniewang314/main/ap-rbOk5oJPnpMM1OaAyIyOYG

The unmodified `meta.json` records runtime, checkpoint, engine settings, exact
localization token IDs and hashes of the frozen baseline input files.

## Chunk localization

Scoring the same short sequence with chunks of 16 versus 256 first diverged
at attention: embedding, first-layer input norm, fused QKV, Q norm and K norm
were exactly identical. Same-input replay of fused QKV and gate/up projections
at the two matrix shapes also matched exactly, so those first-layer GEMMs did
not explain this particular discrepancy.

The first-layer attention output differed by only 0.0005375 relative RMS across
chunk sizes. Each actual chunk's attention matched explicit fp32 causal
attention on its own post-RoPE Q/K/V to 0.00151–0.00221 relative RMS (0.001884
for the unchunked forward). Small early differences grew through the network;
final-layer output differed by 0.01804 relative RMS. This is consistent with
accumulated attention/rounding differences, but does not prove that all
end-to-end differences are numerical or establish full cache correctness.

## Existing response calibration

The first four nonempty responses in the frozen baseline drift file were scored
with full-attention SparseSpec. Only response token logprobs were summed,
including the first response token's score given the prompt. Saved vLLM scores
and token counts came from `results/baseline-vllm-seed0/drift/drift.json`, step 0.

| Response | Tokens | Native − vLLM NLL, nats/token |
| --- | ---: | ---: |
| algebra/1018 | 4,459 | +0.001610 |
| algebra/1027 | 3,972 | +0.000666 |
| algebra/1038 | 3,882 | +0.001529 |
| algebra/1061 | 1,636 | +0.000592 |

Across 13,949 tokens the token-weighted difference was **+0.001199 nats/token**.
This signed response-only score is a different quantity from the earlier
absolute fixed-text logprob gap. Four existing responses provide calibration,
not RQ4 equivalence evidence or justification to declare the wrapper ready.
The original HF-bf16 diagnostic remains unmet and no threshold was changed.

Post-run checks found the app stopped with zero tasks and no running containers.
