# Parking sequences on the host at the training batch size

Run 2026-11-30 UTC from `6007661`, one `H100!`, 9.9 min. Status: **passed**.
Runner: `ssgrpo/engine/sparsespec_fastmode.py::run_scale_pressure`.

**Why.** Every RQ4 and RQ2 set, and the batch-256 sweep cells, need more KV
memory than the 524,288-token GPU pool, so they run with sequences parked on
the host. At the adapter-5 settings (CUDA graphs, async scheduling) that path had
only run on a 4,096-token pool with 16 short responses.

**What.** The first training batch (16 prompts × 8, T=1.0, 16,384-token cap,
checkpoint 0, seed 0) twice: with the default pool, and with a 196,608-token pool
that cannot hold the batch (its peak is about 0.33–0.40M tokens). Every response
is then re-scored by the engine's eager full-attention `prompt_logprobs`, which
uses a fresh pool and is not affected by parking.

| | Pool | Pages parked and restored | Park events | Rollout s | Self-scored NLL / token | Acceptance | Correct | Mean length |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| roomy | 524,288 | 0 | 0 | 158.1 | 0.2867 | 0.701 | 97/128 | 6,873 |
| tight | 196,608 | 307,246 | 99 | 232.5 | 0.2891 | 0.698 | 94/128 | 7,020 |

- NLL gap +0.0024 nats/token (tolerance 0.025, about three standard errors);
  the worst single response is 0.480 vs 0.490. Corrupted KV would raise both.
- All pages were recovered, all forwards ran through captured graphs, and the
  verification-buffer peak was 62,228 and 59,648 tokens against a 256K limit.
- Parking costs time: the tight run took 1.47× as long. That is a measured
  property of the engine under memory pressure, relevant to the batch-256 cells.

Limits: one run per pool with different sampled trajectories; the correct-answer
and length differences (3 answers, 147 tokens) are within what two runs of the
same engine show. This is a corruption check, not the RQ4 equivalence test.
