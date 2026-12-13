"""Engine-agnostic generation / benchmark harness (docs/INTERFACES.md, results/README.md).

The same code drives vLLM (C's Modal app) and SparseSpec (B's), so both arms write
byte-compatible outputs. Only the engine factory differs.

    from ssgrpo.bench import GenJob, ScoreJob, run_gen_jobs, run_score_jobs
    jobs = [GenJob(run="rq4-vllm-seed0", label="step000", ckpt=0, prompts="rq4", n=8, seed=0)]
    run_gen_jobs(jobs, out_root="/vol/results")

Output layout per run (``<out_root>/<run>/``):
  meta.json                     run-level env/engine info + one entry per label (spec and summary)
  samples/<label>.jsonl.gz      one line per sample: id, sample_idx, finish_reason, n_tokens, reward,
                                engine_logprob_sum (if the engine returns logprobs), resp_ids (optional)
  engine_logs/<label>.jsonl.gz  engine log schema v1, one line per decode step / draft round
  scores/<label>.ckpt<KKK>.jsonl.gz   common-scorer NLL: id, sample_idx, logprob_sum, n_tokens

Heavy GPU libraries are imported lazily, so ``import ssgrpo.bench`` works on a laptop.
"""

from ssgrpo.bench.jobs import GenJob, ScoreJob, run_gen_jobs, run_score_jobs  # noqa: F401
