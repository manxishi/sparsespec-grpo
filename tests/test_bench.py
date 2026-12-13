"""Harness bookkeeping with a fake engine (no GPU, no downloads)."""

import json

import pytest

from ssgrpo.bench import GenJob, ScoreJob, run_gen_jobs, run_score_jobs
from ssgrpo.bench import prompts as P
from ssgrpo.bench.fake import FakeEngine, FakeTokenizer
from ssgrpo.bench.jobs import read_jsonl_gz
from ssgrpo.bench.memory import MemorySampler
from ssgrpo.results import read_jsonl


def _items(spec, tok):
    k = {"a": 3, "b": 2}[spec]
    return [{"id": f"{spec}/{i}", "prompt_ids": [100 + i] * (5 + i), "answer": "42" if i % 2 == 0 else "7"} for i in range(k)]


@pytest.fixture
def fake(monkeypatch):
    monkeypatch.setattr(P, "resolve", _items)
    made = []

    def make(kw):
        made.append(kw)
        return FakeEngine(**kw)

    return dict(tokenizer=FakeTokenizer(), make_engine=make, model_kwargs=lambda k: {"model": "m", "revision": f"step-{k:03d}"},
                reward_workers=1, made=made)


def _run(fake, jobs, root):
    kw = {k: v for k, v in fake.items() if k != "made"}
    return run_gen_jobs(jobs, root, **kw)


def test_prompt_spec_parse():
    assert P.parse("rq4") == ("rq4", None, None)
    assert P.parse("rq4[10:20]") == ("rq4", 10, 20)
    assert P.parse("train[:32]") == ("train", None, 32)
    assert P.parse("train_step:1") == ("train", 0, 16)
    assert P.parse("train_step:26") == ("train", 400, 416)
    with pytest.raises(ValueError):
        P.parse("math500")


def test_gen_outputs_layout_and_rewards(fake, tmp_path):
    jobs = [GenJob(run="r", label="x", ckpt=0, prompts="a", n=4, max_tokens=40, engine_kwargs={"max_len": 60})]
    out = _run(fake, jobs, tmp_path)
    s = out["r/x"]
    assert s["n_samples"] == 12 and s["n_prompts"] == 3
    samples = read_jsonl_gz(tmp_path / "r" / "samples" / "x.jsonl.gz")
    assert [(r["id"], r["sample_idx"]) for r in samples] == [(f"a/{i}", k) for i in range(3) for k in range(4)]
    for r in samples:
        assert r["n_tokens"] == len(r["resp_ids"]) and r["engine_logprob_sum"] == -0.5 * r["n_tokens"]
        # fake answers "42": correct for even prompts, unless truncated
        want = 1.0 if (r["finish_reason"] == "stop" and int(r["id"].split("/")[1]) % 2 == 0) else 0.0
        assert r["reward"] == want, r
    assert any(r["finish_reason"] == "length" for r in samples) and any(r["finish_reason"] == "stop" for r in samples)
    assert s["len/truncation_rate"] == sum(r["finish_reason"] == "length" for r in samples) / 12

    logs = read_jsonl(tmp_path / "r" / "engine_logs" / "x.jsonl.gz")
    assert logs[0]["v"] == 1 and logs[0]["run"] == "r" and logs[0]["step"] == 0 and logs[0]["active_seqs"] == 12
    assert sum(x["tokens_emitted"] for x in logs) == sum(r["n_tokens"] for r in samples) == s["tokens_total"]
    assert [x["i"] for x in logs] == list(range(len(logs)))

    meta = json.loads((tmp_path / "r" / "meta.json").read_text())
    lab = meta["labels"]["x"]
    assert lab["status"] == "done" and lab["checkpoint"] == {"model": "m", "revision": "step-000"} and lab["spec"]["n"] == 4
    assert fake["made"][0] == {"model": "m", "revision": "step-000", "seed": 0, "max_len": 60}
    assert "mem/gpu_peak_gb" in s


def test_engine_reuse_resume_and_no_resp_ids(fake, tmp_path):
    jobs = [
        GenJob(run="r", label="a1", prompts="a", n=2, max_tokens=30),
        GenJob(run="r", label="b1", prompts="b", n=2, max_tokens=30, save_resp_ids=False),  # same engine
        GenJob(run="r", label="a2", prompts="a", n=2, max_tokens=30, seed=1),  # new engine
    ]
    _run(fake, jobs, tmp_path)
    assert len(fake["made"]) == 2
    meta = json.loads((tmp_path / "r" / "meta.json").read_text())
    assert [meta["labels"][k]["engine_job_index"] for k in ("a1", "b1", "a2")] == [0, 1, 0]
    assert "resp_ids" not in read_jsonl_gz(tmp_path / "r" / "samples" / "b1.jsonl.gz")[0]
    # rerun: all labels done -> nothing generated, no new engines
    _run(fake, jobs, tmp_path)
    assert len(fake["made"]) == 2


def test_fresh_seed_reproducible_across_runs(fake, tmp_path):
    j = lambda run: GenJob(run=run, label="x", prompts="a", n=3, max_tokens=50, seed=5)  # noqa: E731
    _run(fake, [j("p")], tmp_path)
    _run(fake, [j("q")], tmp_path)
    a = read_jsonl_gz(tmp_path / "p" / "samples" / "x.jsonl.gz")
    b = read_jsonl_gz(tmp_path / "q" / "samples" / "x.jsonl.gz")
    assert a == b


def test_duplicate_labels_rejected(fake, tmp_path):
    with pytest.raises(AssertionError):
        _run(fake, [GenJob(run="r", label="x", prompts="a"), GenJob(run="r", label="x", prompts="b")], tmp_path)


def test_score_jobs(fake, tmp_path):
    _run(fake, [GenJob(run="r", label="x", prompts="a", n=2, max_tokens=30)], tmp_path)
    kw = dict(tokenizer=fake["tokenizer"], make_engine=fake["make_engine"], model_kwargs=fake["model_kwargs"])
    out = run_score_jobs([ScoreJob(run="r", label="x", ckpt=50)], tmp_path, **kw)
    s = out["r/x.ckpt050"]
    assert abs(s["nll_per_token"] - 0.25) < 1e-12
    rows = read_jsonl_gz(tmp_path / "r" / "scores" / "x.ckpt050.jsonl.gz")
    samples = read_jsonl_gz(tmp_path / "r" / "samples" / "x.jsonl.gz")
    assert [(r["id"], r["sample_idx"], r["n_tokens"]) for r in rows] == [(r["id"], r["sample_idx"], r["n_tokens"]) for r in samples]
    assert fake["made"][-1]["revision"] == "step-050" and fake["made"][-1]["return_logprobs"] is False
    n_made = len(fake["made"])
    run_score_jobs([ScoreJob(run="r", label="x", ckpt=50)], tmp_path, **kw)  # cached
    assert len(fake["made"]) == n_made


def test_memory_sampler_without_nvml():
    with MemorySampler(interval_s=0.01) as m:
        pass
    s = m.summary()
    assert s["mem/n_samples"] >= 1 and set(s) == {"mem/gpu_peak_gb", "mem/host_rss_peak_gb", "mem/n_samples"}
