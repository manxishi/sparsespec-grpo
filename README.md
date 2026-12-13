# SparseSpec × GRPO

Does sparse self-speculative decoding ([SparseSpec](https://github.com/sspec-project/SparseSpec)) speed up the rollouts of GRPO training without changing what the policy samples?

Final project for MIT 6.5940 (Fall 2026) by Christy Li, Annie Wang and Maggie Shi.

- **Model and data:** Qwen3-1.7B in thinking mode, trained with GRPO on MATH levels 3–5. Each step samples 16 problems × 8 responses at temperature 1, up to 16,384 tokens each.
- **Engines compared:** vLLM 0.33.0 (baseline); SparseSpec at upstream commit `5c9616c`, with our patches and a wrapper that gives it the same interface (`docs/sparsespec/BUILD.md` lists what the wrapper changes); and vLLM with an EAGLE-3 draft head.
- **Compute:** Modal, H100 GPUs (two per training run: one for the engine, one for the trainer).

## Results in brief

Every figure below is recomputed by `./reproduce.sh` from the run outputs committed in `results/`, except the memory row, which is the peak recorded in each run's `meta.json`.

| Question | Result |
| --- | --- |
| Is a whole GRPO step faster? | **1.21×** with SparseSpec (95% CI 1.16–1.26 over the 30 steps of one run per engine, paired by prompt batch). Rollouts alone: 1.32× |
| Are rollouts faster on fixed batches? | 1.27× vLLM's tokens/s on four training batches; 0.96× with speculation switched off in the same engine. Both are against the baseline's in-loop rollouts, which ran about 3% slower than a standalone vLLM run. Across batch sizes 32–256 and length caps 4K–16K: 0.71× to 1.45×, rising with both |
| Are the samples the same? | 11 of 12 equivalence tests pass against vLLM (200 held-out problems × 8 samples at checkpoints 0, 50 and 100; tests and margins were fixed before any of this data existed). The twelfth, accuracy at checkpoint 0, is inconclusive: SparseSpec is 1.3 points higher, 90% interval 0.1 to 2.5, against a margin of ±2 |
| Does draft acceptance hold up as the policy trains? | 0.72–0.73 at checkpoints 0, 50 and 100, with no detectable trend. The policy moved little in this run, so this is a weak test |
| What does it cost? | About 160 GiB of host memory for the SparseSpec engine (128 GiB of it a pinned pool for offloaded KV caches), against vLLM's 15 GiB |
| How does a separately trained drafter compare? | vLLM with an EAGLE-3 head was faster than SparseSpec in all eight cells where both ran (seven distinct batches, all at the 16K cap): 1.73× vLLM on the same four training batches, and 1.61–1.70× across batch sizes. SparseSpec's drafts were accepted far more often (0.72 against 0.47 per drafted token, with 8 drafts per round against 2). It was not run inside a training loop |

All speed figures come from single runs. The baseline run is described in `docs/baseline/RESULTS.md`, the SparseSpec build and its validation in `docs/sparsespec/BUILD.md`, and each analysis's method in its script's docstring (`analysis/`).

## Reproducing the results

**One command, no GPU:**

```bash
git clone https://github.com/manxishi/sparsespec-grpo.git && cd sparsespec-grpo
./reproduce.sh
```

This needs Python ≥ 3.11, git, and a network connection for the first install. It creates `.venv`, installs the package, runs the tests, and recomputes every number (`analysis/out/*.json`) and every figure (`figures/`) from the engine logs, samples and metrics in `results/`. It ends by printing the main numbers of the table above. On a laptop it took 3.5 minutes the first time and 2 minutes after that.

```bash
./reproduce.sh check
```

does the same and then fails if any recomputed number differs from the committed one by more than rounding (a relative 10⁻⁹).

Both rewrite tracked files: the PDFs carry a creation time, and a few numbers change in their last digits from one machine to another. `git checkout -- analysis/out figures` undoes that. The versions of numpy, scipy and matplotlib it was checked with are pinned in `constraints.txt`.

**Rerunning the GPU experiments** takes a [Modal](https://modal.com) account (`pip install modal && modal setup`). Build the held-out problem file first (`PYTHONPATH=. .venv/bin/python scripts/make_rq4_heldout.py`; it downloads the public MATH dataset). No other account or secret is needed, except for the baseline training run, which expects a Modal secret named `wandb`. The checkpoints are public on the Hugging Face Hub ([`christykl/sparsespec-grpo-baseline`](https://huggingface.co/christykl/sparsespec-grpo-baseline), branches `step-000` … `step-100`), so nothing has to be trained first.

```bash
./reproduce.sh gpu list          # the experiments behind the table: what each produces, its command, its cost where we recorded it
./reproduce.sh gpu debug         # 5-minute end-to-end check on one H100 (about $0.60)
./reproduce.sh gpu sparsespec-rq1
```

`gpu NAME` shows the command and the Modal workspace it will bill, and asks before launching. When a job has finished, copy its output into `results/` with the `modal volume get` line the script prints, then run `./reproduce.sh` again. `gpu list` covers the research runs. The engine-validation runs described in `docs/sparsespec/BUILD.md` (`results/sparsespec-*-v*`) are separate entry points in `modal_app/sparsespec.py`.

Things to know before rerunning on a GPU:

- **vLLM rollouts from a fixed checkpoint are reproducible for a fixed seed; SparseSpec's are not.** A SparseSpec rerun draws different samples, so its numbers will be close to ours but not identical.
- **A rerun of either training run diverges from ours after step 1**, because the trainer's backward pass is not bitwise deterministic and sampling at temperature 1 amplifies the difference. The training rollouts' token ids were not saved, and the baseline's trainer state was deleted, so that run cannot be resumed.
- **SparseSpec needs about 160 GiB of host memory**, which the job definitions request.
- **The SparseSpec image is built from source on first use** (`--portable`). Our own runs reused an image already built in one workspace, and we have not repeated the build in another, so this path is untested.
- **We ran the GPU jobs by hand, not through this script.** The commands it launches are the ones each job's file documents.

## Repository map

| Path | What it is |
| --- | --- |
| `reproduce.sh`, `constraints.txt` | The one-command entry point described above, and the library versions it was checked with |
| `ssgrpo/` | The Python package: fixed settings (`config.py`), data and reward, the GRPO trainer and loop, the engine interface, and the vLLM and SparseSpec engine wrappers (`engine/`) |
| `ssgrpo/bench/`, `ssgrpo/stats.py` | Engine-agnostic generation and scoring harness; equivalence tests |
| `modal_app/` | The Modal jobs: `baseline.py` (vLLM training run), `bench.py` (vLLM rollouts and the common scorer), `sparsespec.py` (SparseSpec build, validation, rollouts and training run), `eagle3.py` (EAGLE-3 on vLLM) |
| `analysis/` | One script per result; they read `results/` and write `analysis/out/` and `figures/` |
| `results/` | Outputs of every run: engine logs, per-step metrics, samples, scores (`results/README.md` is the data dictionary) |
| `data/rq4_heldout_ids.json` | Ids and a checksum of the 200 held-out MATH test problems used for the sample comparison. The problem texts are not redistributed: `python scripts/make_rq4_heldout.py` (or the first use) rebuilds `data/rq4_heldout.jsonl` from the public dataset |
| `docs/baseline/`, `docs/sparsespec/` | The baseline run; the SparseSpec build and validation log |
| `docs/INTERFACES.md` | The contracts every engine follows: interface, log schema, checkpoint layout |
| `tests/` | `python -m pytest tests/ -q -m "not slow"` |

## Development

`docs/INTERFACES.md` has the contracts every engine follows, and `results/README.md` says how to add a run.

```bash
python3 -m venv .venv && source .venv/bin/activate    # Python ≥ 3.11
pip install -e ".[dev]"
python -m pytest tests/ -q -m "not slow"
```

Log in to your own Modal account with `modal setup` and check it with `modal profile current`. Create the secrets your jobs need in your own workspace, from your own terminal.

## License

MIT (`LICENSE`), except the Latin Modern Sans fonts in `analysis/fonts/`, which keep their own terms (GUST Font License). The held-out problems themselves come from the MATH dataset (Hendrycks et al., 2021) and are downloaded, not included. SparseSpec itself is not included; it is cloned from its upstream repository at build time under its own licence.
