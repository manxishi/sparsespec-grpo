# Fast-mode validation v1: sampling checks pass; the weight-freshness check was badly designed

Run 2026-11-30 UTC from `ea30c9e`, app `ap-a80uUlES4oPFRNHqyo38mZ`, one `H100!`,
5.6 min. Runner `ssgrpo/engine/sparsespec_fastmode.py`, reviewed by two agents
before launch. `meta.json` has status `failed` because of the last check below.

Each set is 4 held-out prompts × 4 samples, T=1.0, 1,024-token cap, 8 requests
at once. Every response is re-scored by the engine's own eager full-attention
`prompt_logprobs`; the table gives mean negative log-likelihood (NLL) per token.
Corrupted KV or stale inputs would raise it sharply. Tolerance between sets:
0.08 nats/token (a corruption smoke threshold, not an equivalence margin).

| Set | Settings | Sparse NLL | Full NLL | Pages parked and restored |
| --- | --- | ---: | ---: | ---: |
| `reference` | adapter-4 mode: eager, synchronous, reserved admission | 0.1848 | 0.1836 | 0 |
| `fast` | graphs + async, pool large enough | 0.1794 | 0.1790 | 0 |
| `fast-pressure` | graphs + async, 4,096-token pool (too small) | 0.1871 | 0.1820 | 8,069 / 8,266 |

- **Passed:** graphs + async sample like the previously validated mode (gaps
  ≤ 0.005), with speculation on and off. Under forced memory pressure, 19 (sparse)
  and 20 (full) requests were parked on the host and restored while forwards ran
  asynchronously, with the same NLL and draft acceptance (0.808–0.815).
- **Failed, by test design:** the in-place weight-freshness check halved the
  final norm gain. Under that model each response either stays coherent
  (~0.3 nats/token) or collapses into noise (~10), so a 16-response mean only
  counts collapses: in-place 3 of 16 (mean 2.26), cold 6 of 16 (mean 3.53),
  Fisher p = 0.43. An independent analysis found the unperturbed model never
  starts a response with a non-`<think>` token (0 of 96) while 7 of 16 in-place
  responses did, which rules out graphs reading the old gain. The redesigned
  check is `results/sparsespec-fastmode-v2/`; all tensors are covered by
  `results/sparsespec-graph-sync-v2/`.
