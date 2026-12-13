# Wrapper validation attempt 1 (failed before model parity)

Command:

```bash
.venv/bin/modal run --detach --profile anniewang314 modal_app/sparsespec.py::smoke --run sparsespec-wrapper-smoke-v1
```

Code: `fdaff5f99da9f94d25f5bf642f921baf90d6d829`.
[Modal run](https://modal.com/apps/anniewang314/main/ap-JvS9BQFKG4Bd1DBp7N1dih).

The image warmup loaded Qwen3, exercised full-attention scoring and generated
four short speculative responses successfully. The separate validation runner
then failed because it accessed a nonexistent `solution` field in the frozen
held-out data. The schema provides `answer`; the corrected runner uses it to
construct fixed diagnostic scoring text. No validation samples, probability
parity result, or weight-sync result were produced by this attempt.

`meta.json` is the unmodified diagnostic output from the B-owned Volume. The
retry uses a new run folder. No running containers remained after this attempt.
