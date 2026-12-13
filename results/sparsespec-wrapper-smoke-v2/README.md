# Wrapper validation attempt 2 (probability diagnostic failed)

Command:

```bash
.venv/bin/modal run --detach --profile anniewang314 modal_app/sparsespec.py::smoke --run sparsespec-wrapper-smoke-v2
```

Code: `7b3a776ffb607ebef6364633a1b2fa8431bf4612`.
[Modal run](https://modal.com/apps/anniewang314/main/ap-bIr64hOJgAJx5INoJmpdxq).

The corrected runner reached full-model probability comparison on 116 scoring
tokens. Mean absolute log-probability difference between SparseSpec's full-cache
path and an HF bf16 eager reference was **0.0410483** (maximum **0.424306**),
above the runner's diagnostic threshold of 0.03. The threshold is a local model
implementation diagnostic, not the team's RQ4 equivalence margin or the agreed
cold-vs-in-place weight-sync threshold.

The cause is not established. This result does not by itself prove an error in
the rejection sampler. The job stopped before its held-out generation and
weight-sync checks, so no research samples or weight-sync pass are claimed.
Image warmup again completed real-model scoring and four short speculative
responses before the separate validation function started.

`meta.json` is the unmodified output from the B-owned Volume. Both validation
attempts are preserved. No running containers remained after this attempt.
The workspace billing snapshot after cleanup was $0.96477850 metered and $0
billed after credits; billing may lag and this is not per-app cost attribution.

Further GPU attempts paused after the two unsuccessful
wrapper-validation attempts, pending the human's direction.
