"""Generation and scoring jobs for the harness. See ssgrpo/bench/__init__.py for the output layout.

Both runners are resumable: a label (or score) already recorded as done in ``meta.json``
is skipped, so a retried Modal call only redoes the missing work.

Engines: consecutive jobs with the same (checkpoint, seed, engine_kwargs) share one engine
(each container start + model load costs minutes). A shared engine's RNG has moved on, so
only the first job on an engine reproduces a fresh ``seed``; ``meta.json`` records each
job's position on its engine (``engine_job_index``). Give RQ4 sample sets their own
(checkpoint, seed) so every one of them starts on a fresh engine.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterable

from ssgrpo import config as C
from ssgrpo.bench import prompts as P
from ssgrpo.bench.memory import MemorySampler
from ssgrpo.engine.interface import write_step_logs

VLLM_FACTORY = "ssgrpo.engine.vllm_engine:VLLMEngine"
# Scorer: plain vLLM, prefill only. Every engine's samples are scored by this one engine.
SCORER_KWARGS = {"max_num_seqs": 256, "return_logprobs": False}


@dataclass
class GenJob:
    run: str  # output folder: <out_root>/<run>/
    label: str  # unique within the run, e.g. "step000" or "bs128-cap16k"
    ckpt: int = 0  # baseline checkpoint step (ssgrpo.results.checkpoint)
    prompts: str = "rq4"  # prompt-set spec, see ssgrpo/bench/prompts.py
    n: int = C.SAMPLES_PER_PROMPT
    max_tokens: int = C.MAX_RESPONSE_TOKENS
    temperature: float = C.ROLLOUT_TEMPERATURE
    seed: int = 0  # engine seed
    engine_kwargs: dict = field(default_factory=dict)  # extra engine constructor kwargs, e.g. max_num_seqs
    save_resp_ids: bool = True  # needed for NLL scoring; turn off for pure timing sweeps
    log_step: int | None = None  # "step" field of the engine-log lines (default: ckpt)

    def engine_key(self) -> tuple:
        return (self.ckpt, self.seed, json.dumps(self.engine_kwargs, sort_keys=True))


@dataclass
class ScoreJob:
    run: str  # run whose samples/<label>.jsonl.gz get scored (must contain resp_ids)
    label: str
    ckpt: int  # score under this baseline checkpoint

    @property
    def key(self) -> str:
        return f"{self.label}.ckpt{self.ckpt:03d}"


# ============================================================================ file helpers
def write_jsonl_gz(path: Path, recs: Iterable[dict]) -> None:
    """Deterministic gzip (like `gzip -9 -n`), written atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=9, mtime=0) as gz:
        for r in recs:
            gz.write((json.dumps(r) + "\n").encode())
    tmp.replace(path)


def read_jsonl_gz(path: Path) -> list[dict]:
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f if line.strip()]


def prompts_sha(prompt_ids: list[list[int]]) -> str:
    """Fingerprint of the exact token ids an engine received (compare across arms)."""
    return hashlib.sha256(json.dumps(prompt_ids).encode()).hexdigest()[:16]


def load_meta(run_dir: Path) -> dict:
    p = run_dir / "meta.json"
    return json.loads(p.read_text()) if p.exists() else {}


def save_meta(run_dir: Path, meta: dict) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    tmp = run_dir / "meta.json.tmp"
    tmp.write_text(json.dumps(meta, indent=2, default=str))
    tmp.replace(run_dir / "meta.json")


def _noop() -> None:
    pass


def _default_tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(C.MODEL_ID)


def _default_model_kwargs(ckpt: int) -> dict:
    from ssgrpo.results import checkpoint

    return checkpoint(ckpt)


def _client_maker(factory: str, gpu: str) -> Callable[[dict], object]:
    def make(kwargs: dict):
        from ssgrpo.engine.worker import EngineClient

        return EngineClient(factory, gpu=gpu, **kwargs)

    return make


def _engine_info(eng) -> dict:
    return getattr(eng, "info", None) or {"name": getattr(eng, "name", "?"), "version": getattr(eng, "version", "?")}


# ============================================================================ generation
def summarize(res, rewards: list[float], n_prompts: int, n: int) -> dict:
    """Per-label summary: the rollout metrics of the training loop plus accuracy."""
    from ssgrpo.grpo_loop import rollout_metrics

    total = n_prompts * n
    m = rollout_metrics(res, total)
    per_prompt = [sum(rewards[i * n : (i + 1) * n]) / n for i in range(n_prompts)]
    m.update(
        {
            "n_prompts": n_prompts,
            "n": n,
            "n_samples": total,
            "tokens_total": sum(len(r.token_ids) for r in res.rollouts),
            "reward/mean": sum(rewards) / len(rewards),
            "reward/frac_prompts_all_equal": sum(p in (0.0, 1.0) for p in per_prompt) / n_prompts,
        }
    )
    return m


def run_gen_jobs(
    jobs: list[GenJob],
    out_root: str | Path,
    *,
    factory: str = VLLM_FACTORY,
    gpu: str = "0",
    tokenizer=None,
    make_engine: Callable[[dict], object] | None = None,
    model_kwargs: Callable[[int], dict] = _default_model_kwargs,
    commit: Callable[[], None] = _noop,
    env: dict | None = None,
    reward_workers: int = 8,
) -> dict[str, dict]:
    """Run generation jobs in order; returns {f"{run}/{label}": summary}.

    ``make_engine(kwargs)`` builds an engine (default: EngineClient(factory, gpu, **kwargs));
    kwargs = model_kwargs(ckpt) + {"seed": seed} + job.engine_kwargs."""
    from ssgrpo.reward import score_batch

    out_root = Path(out_root)
    labels = [(j.run, j.label) for j in jobs]
    assert len(set(labels)) == len(labels), "duplicate (run, label)"
    tok = tokenizer or _default_tokenizer()
    make_engine = make_engine or _client_maker(factory, gpu)
    prompt_cache: dict[str, list[dict]] = {}
    out: dict[str, dict] = {}

    todo = []
    for j in jobs:
        meta = load_meta(out_root / j.run)
        done = meta.get("labels", {}).get(j.label, {}).get("status") == "done"
        if done and (out_root / j.run / "samples" / f"{j.label}.jsonl.gz").exists():
            print(f"[bench] skip {j.run}/{j.label} (done)")
            out[f"{j.run}/{j.label}"] = meta["labels"][j.label]["summary"]
        else:
            todo.append(j)

    eng, eng_key, eng_jobs, eng_init_s, info = None, None, 0, 0.0, {}
    try:
        for j in todo:
            if j.engine_key() != eng_key:
                if eng is not None:
                    eng.close()
                kwargs = {**model_kwargs(j.ckpt), "seed": j.seed, **j.engine_kwargs}
                t0 = time.time()
                eng = make_engine(kwargs)
                eng_init_s = time.time() - t0
                eng_key, eng_jobs, info = j.engine_key(), 0, _engine_info(eng)
                print(f"[bench] engine up in {eng_init_s:.0f}s: {info} {kwargs}")

            if j.prompts not in prompt_cache:
                prompt_cache[j.prompts] = P.resolve(j.prompts, tok)
            items = prompt_cache[j.prompts]
            prompt_ids = [it["prompt_ids"] for it in items]

            gpu_index = int(gpu.split(",")[0]) if gpu.split(",")[0].isdigit() else 0
            with MemorySampler(gpu_index=gpu_index) as mem:
                res = eng.generate(prompt_ids, j.n, j.temperature, j.max_tokens)
            assert len(res.rollouts) == len(items) * j.n, (len(res.rollouts), len(items), j.n)

            t0 = time.time()
            texts = [tok.decode(r.token_ids, skip_special_tokens=False) for r in res.rollouts]
            golds = [it["answer"] for it in items for _ in range(j.n)]
            rewards = score_batch([(t, g, r.finish_reason) for t, g, r in zip(texts, golds, res.rollouts)], workers=reward_workers)
            reward_s = time.time() - t0

            run_dir = out_root / j.run
            recs = []
            for k, (r, rew) in enumerate(zip(res.rollouts, rewards)):
                it = items[k // j.n]
                rec = {"id": it["id"], "sample_idx": k % j.n, "finish_reason": r.finish_reason, "n_tokens": len(r.token_ids), "reward": rew}
                if r.logprobs is not None:
                    rec["engine_logprob_sum"] = float(sum(r.logprobs))
                if j.save_resp_ids:
                    rec["resp_ids"] = list(r.token_ids)
                recs.append(rec)
            write_jsonl_gz(run_dir / "samples" / f"{j.label}.jsonl.gz", recs)

            engine_name = res.meta.get("engine", info.get("name", "?"))
            log_path = run_dir / "engine_logs" / f"{j.label}.jsonl.gz"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(log_path, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=9, mtime=0) as gz:
                with io.TextIOWrapper(gz, encoding="utf-8") as fh:
                    write_step_logs(fh, res.step_logs, run=j.run, step=j.ckpt if j.log_step is None else j.log_step, engine=engine_name, t_start=res.t_start)

            summary = summarize(res, rewards, len(items), j.n)
            summary.update(mem.summary())
            summary.update({"time/reward_s": reward_s, "engine_init_s": eng_init_s if eng_jobs == 0 else 0.0})

            meta = load_meta(run_dir)
            meta.setdefault("run", j.run)
            meta["factory"] = factory
            meta["engine"] = info
            if env:
                meta["env"] = env
            meta.setdefault("labels", {})[j.label] = {
                "status": "done",
                "spec": asdict(j),
                "checkpoint": model_kwargs(j.ckpt),
                "prompts_sha": prompts_sha(prompt_ids),
                "engine_meta": res.meta,
                "engine_job_index": eng_jobs,
                "summary": summary,
                "t_done": time.time(),
            }
            save_meta(run_dir, meta)
            commit()
            eng_jobs += 1
            out[f"{j.run}/{j.label}"] = summary
            print(f"[bench] {j.run}/{j.label}: {summary['time/rollout_s']:.0f}s, {summary['rollout/tokens_per_s']:.0f} tok/s, "
                  f"reward {summary['reward/mean']:.3f}, mean len {summary['len/mean']:.0f}")
    finally:
        if eng is not None:
            eng.close()
    return out


# ============================================================================ common NLL scorer
def run_score_jobs(
    jobs: list[ScoreJob],
    out_root: str | Path,
    *,
    gpu: str = "0",
    tokenizer=None,
    make_engine: Callable[[dict], object] | None = None,
    model_kwargs: Callable[[int], dict] = _default_model_kwargs,
    commit: Callable[[], None] = _noop,
    chunk: int = 200,
) -> dict[str, dict]:
    """Score sample sets under a checkpoint with one common vLLM scorer (prefill only, T=1 raw logprobs).

    Writes scores/<label>.ckpt<KKK>.jsonl.gz and meta["scores"][key] in the sample set's run folder.
    Prompts are rebuilt from the label's prompt spec and checked against its prompts_sha."""
    out_root = Path(out_root)
    tok = tokenizer or _default_tokenizer()
    make_engine = make_engine or _client_maker(VLLM_FACTORY, gpu)
    out: dict[str, dict] = {}
    todo = []
    for j in jobs:
        meta = load_meta(out_root / j.run)
        if meta.get("scores", {}).get(j.key, {}).get("status") == "done":
            out[f"{j.run}/{j.key}"] = meta["scores"][j.key]
        else:
            todo.append(j)
    todo.sort(key=lambda j: j.ckpt)  # stable: one scorer per checkpoint

    eng, eng_ckpt = None, None
    try:
        for j in todo:
            run_dir = out_root / j.run
            meta = load_meta(run_dir)
            lab = meta["labels"][j.label]
            samples = read_jsonl_gz(run_dir / "samples" / f"{j.label}.jsonl.gz")
            assert samples and "resp_ids" in samples[0], f"{j.run}/{j.label} has no resp_ids"
            items = P.resolve(lab["spec"]["prompts"], tok)
            assert prompts_sha([it["prompt_ids"] for it in items]) == lab["prompts_sha"], "prompt ids changed"
            pid = {it["id"]: it["prompt_ids"] for it in items}

            if j.ckpt != eng_ckpt:
                if eng is not None:
                    eng.close()
                eng = make_engine({**model_kwargs(j.ckpt), "seed": 0, **SCORER_KWARGS})
                eng_ckpt = j.ckpt
            call = getattr(eng, "call", None)
            score = (lambda xs: call("score_responses", xs)) if call else eng.score_responses
            t0 = time.time()
            scores = []
            for a in range(0, len(samples), chunk):
                scores += score([(pid[s["id"]], s["resp_ids"]) for s in samples[a : a + chunk]])
            dt = time.time() - t0
            write_jsonl_gz(
                run_dir / "scores" / f"{j.key}.jsonl.gz",
                ({"id": s["id"], "sample_idx": s["sample_idx"], "logprob_sum": lp, "n_tokens": nt} for s, (lp, nt) in zip(samples, scores)),
            )
            ntok = sum(nt for _, nt in scores)
            summ = {
                "status": "done",
                "label": j.label,
                "ckpt": j.ckpt,
                "checkpoint": model_kwargs(j.ckpt),
                "scorer": {"factory": VLLM_FACTORY, **SCORER_KWARGS},
                "n_samples": len(samples),
                "n_tokens": ntok,
                "nll_per_token": -sum(lp for lp, _ in scores) / max(ntok, 1),
                "score_s": dt,
            }
            meta = load_meta(run_dir)
            meta.setdefault("scores", {})[j.key] = summ
            save_meta(run_dir, meta)
            commit()
            out[f"{j.run}/{j.key}"] = summ
            print(f"[score] {j.run}/{j.key}: nll/token {summ['nll_per_token']:.4f} over {ntok} tokens in {dt:.0f}s")
    finally:
        if eng is not None:
            eng.close()
    return out
