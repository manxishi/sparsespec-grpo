# Does temperature reach SparseSpec sampling?

Run 2026-11-30 UTC, one `H100!`, 1.1 min. Status: **passed**.
Runner: `ssgrpo/engine/sparsespec_fastmode.py::run_temperature_check`.

**Why.** RQ2 found draft acceptance at T=0.65 almost equal to T=1.0
(0.7245 vs 0.7252 at checkpoint 0). Before reporting that, check that the lower
temperature is really applied.

**What.** One engine (checkpoint 0, adapter-5 defaults), 8 held-out prompts × 4
samples, 1,024-token cap, generated at three temperatures. Every response is
scored by the engine's eager full-attention pass at T=1, i.e. by the untempered
model. Sampling at a lower temperature must give more probable tokens (lower
NLL) and samples of one prompt that agree for longer.

| Sampling temperature | NLL per token under the T=1 model | Mean shared opening within a prompt (tokens) | Draft acceptance |
| ---: | ---: | ---: | ---: |
| 1.0 | 0.186 | 21.5 | 0.817 |
| 0.65 | 0.132 | 34.5 | 0.809 |
| 0.3 | 0.099 | 56.9 | 0.808 |

Temperature is applied: NLL falls by 29% and then 24%, and shared openings
lengthen. Acceptance does not move with it (0.808–0.817). So the RQ2 result is
a property of the method on this model, not a missing setting.

Acceptance is higher here than in the research sets (0.81 vs 0.72) because these
responses stop at 1,024 tokens, where the sparse draft still sees a large share
of the context (at least 128 positions).
