"""The EAGLE-3 presets must be the existing presets with only the drafter added."""

from dataclasses import asdict

from ssgrpo import config as C
from ssgrpo.bench.jobs import GenJob, ScoreJob
from ssgrpo.engine import eagle3_research as E
from ssgrpo.engine import sparsespec_research as S


def strip(job, also=()):
    d = asdict(job)
    d["engine_kwargs"] = {k: v for k, v in d["engine_kwargs"].items() if k != "speculative_config"}
    return {k: v for k, v in d.items() if k not in ("run", *also)}


def test_speed_presets_match_the_sparsespec_ones_except_run_name_and_drafter():
    assert [strip(j) for j in E.rq1_rerun()] == [strip(j) for j in S.rq1_rerun()]
    sixteen_k = [j for j in S.rq1_sweep() if j.max_tokens == 16384]
    assert [strip(j) for j in E.rq1_sweep()] == [strip(j) for j in sixteen_k]
    assert [j.label for j in E.rq1_sweep()] == ["bs32-cap16k", "bs64-cap16k", "bs128-cap16k", "bs256-cap16k"]
    assert {j.run for j in E.rq1_rerun()} == {"rq1-vllm-eagle3"}
    assert {j.run for j in E.rq1_sweep()} == {"rq1-sweep-vllm-eagle3"}


def test_acceptance_sets_match_the_sparsespec_rq4_sets_except_samples_per_prompt():
    ours, theirs = E.acceptance(), S.rq4()
    assert [strip(j, ("n",)) for j in ours] == [strip(j, ("n",)) for j in theirs]
    assert [j.n for j in ours] == [2, 2, 2] and {j.run for j in ours} == {"rq2-vllm-eagle3-seed0"}
    assert all(j.save_resp_ids and j.temperature == C.ROLLOUT_TEMPERATURE and j.max_tokens == C.MAX_RESPONSE_TOKENS for j in ours)
    assert [(s.run, s.label, s.ckpt) for s in E.acceptance_scores()] == [(j.run, j.label, j.ckpt) for j in ours]


def test_every_generation_job_uses_the_one_drafter_config_except_the_plain_control():
    for name, jobs in E.presets().items():
        gen = [j for j in jobs if isinstance(j, GenJob)]
        pairs = [(j.run, j.label) for j in gen]
        assert gen and len(set(pairs)) == len(pairs), name
        for j in gen:
            if j.run in ("debug-vllm-plain", "rq1-vllm-control-b"):
                assert "speculative_config" not in j.engine_kwargs
            else:
                assert j.engine_kwargs["speculative_config"] == E.SPECULATIVE_CONFIG
                assert j.engine_kwargs["speculative_config"] is not E.SPECULATIVE_CONFIG  # a copy per job
            assert j.seed == (E.CHECK_SEED if j.run == E.CHECK_RUN else 0)
            assert set(j.engine_kwargs) <= {"max_num_seqs", "speculative_config"}
        for s in (j for j in jobs if isinstance(j, ScoreJob)):
            assert (s.run, s.label) in pairs, name
    assert E.SPECULATIVE_CONFIG == {"method": "eagle3", "model": "AngelSlim/Qwen3-1.7B_eagle3",
                                    "revision": "94441b48acc5804677ae12259617c83323b543a9", "num_speculative_tokens": 2}


def test_plain_control_is_the_committed_vllm_rerun_job():
    import json
    from pathlib import Path

    theirs = json.loads((Path(__file__).parent.parent / "results" / "rq1-vllm" / "meta.json").read_text())["labels"]["train-step1"]["spec"]
    (ours,) = E.plain_control()
    assert {k: v for k, v in asdict(ours).items() if k != "run"} == {k: v for k, v in theirs.items() if k != "run"}
    assert E.presets()["rq1-rerun"][0] == ours


def test_rq4_check_is_the_committed_vllm_rq4_job_with_the_drafter_and_a_fresh_seed():
    import json
    from pathlib import Path

    results = Path(__file__).parent.parent / "results"
    gen, score = E.rq4_check()
    for ref in ("rq4-vllm-seed0", "rq4-vllm-seed1"):
        theirs = json.loads((results / ref / "meta.json").read_text())["labels"]["step000"]["spec"]
        assert {k: v for k, v in strip(gen).items() if k != "seed"} == {k: v for k, v in theirs.items() if k not in ("run", "seed")}
        assert gen.seed != theirs["seed"]
    assert gen.run == "rq4-vllm-eagle3-seed2" and gen.engine_kwargs["max_num_seqs"] == 256 and gen.save_resp_ids
    assert (score.run, score.label, score.ckpt) == (gen.run, gen.label, gen.ckpt)


def test_debug_runs_the_same_job_with_and_without_the_drafter():
    with_drafter, plain = [j for j in E.debug() if isinstance(j, GenJob)]
    assert strip(with_drafter) == strip(plain)
    assert plain.engine_kwargs == {"max_num_seqs": 64} and plain.n * 16 == 64
