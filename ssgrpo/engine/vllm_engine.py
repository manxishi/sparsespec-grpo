"""vLLM implementation of the shared Engine interface (pinned: vllm==0.33.0).

The engine is driven through ``LLMEngine.add_request`` plus a manual ``step()``
loop rather than one ``LLM.generate()`` call, so each decode step can be logged
(timestamp, active sequences, tokens emitted) in the team's JSONL schema. Logs
are buffered in memory and returned with the result.

Each of the n samples per prompt is submitted as its own request; prefix
caching still shares the prompt's KV across them.

Weight sync is in place: ``collective_rpc("reload_weights", weights_path=...)``
(vLLM's built-in in-place reload), then ``reset_prefix_cache()``.

``speculative_config`` (default None: plain decoding, nothing changes) turns on vLLM's
speculative decoding with a separate drafter, e.g. ``{"method": "eagle3", "model": ...,
"num_speculative_tokens": 2}``. The engine logs then carry ``tokens_drafted`` and
``tokens_accepted`` per step, read from vLLM's own per-step scheduler stats
(``SpecDecodeCounter``). In-place weight sync has not been tested with a drafter attached.
"""

from __future__ import annotations

import time

from ssgrpo import config as C
from ssgrpo.engine.interface import EngineStepLog, Rollout, RolloutResult

VLLM_VERSION = "0.33.0"


class SpecDecodeCounter:
    """A vLLM stat logger that keeps the draft tokens verified and accepted since the last ``take()``.

    vLLM's scheduler reports, per engine step, ``SchedulerStats.spec_decoding_stats`` with
    ``num_draft_tokens`` (draft tokens verified in that step, summed over requests) and
    ``num_accepted_tokens``; ``LLMEngine.step()`` hands them to every stat logger before it
    returns that step's outputs. Counting notes (vLLM 0.33.0 scheduler):
      * every request verified in a step counts all K of its drafts as drafted, including
        the ones after its first rejection;
      * accepted is counted before a response is cut at EOS or max_tokens, so a response's
        last step can count up to K accepted tokens that are never emitted;
      * a request admitted with one token left to compute (a full prefix-cache hit, or a
        resume after preemption) is padded with K placeholder drafts that count as drafted
        and never as accepted.
    ``totals`` keeps the same counts, the number of (request, step) verifications and
    acceptance by draft position since the last ``reset()``.
    """

    def __init__(self) -> None:
        self.accepted = 0
        self.drafted = 0
        self.reset()

    def reset(self) -> None:
        self.accepted = self.drafted = 0
        self.totals = {"num_drafts": 0, "tokens_drafted": 0, "tokens_accepted": 0, "accepted_per_pos": []}

    def factory(self, vllm_config, engine_index: int = 0) -> "SpecDecodeCounter":
        """vLLM's per-engine stat-logger factory signature; every engine index shares this counter."""
        return self

    def record(self, scheduler_stats, iteration_stats, mm_cache_stats=None, engine_idx: int = 0) -> None:
        stats = getattr(scheduler_stats, "spec_decoding_stats", None)
        if stats is not None:
            self.accepted += int(stats.num_accepted_tokens)
            self.drafted += int(stats.num_draft_tokens)
            t = self.totals
            t["num_drafts"] += int(stats.num_drafts)
            t["tokens_drafted"] += int(stats.num_draft_tokens)
            t["tokens_accepted"] += int(stats.num_accepted_tokens)
            per_pos = [int(x) for x in stats.num_accepted_tokens_per_pos]
            t["accepted_per_pos"] = [a + b for a, b in zip(t["accepted_per_pos"] or [0] * len(per_pos), per_pos)]

    def log(self) -> None:
        pass

    def log_engine_initialized(self) -> None:
        pass

    def take(self) -> tuple[int, int]:
        """(accepted, drafted) since the last call; resets both."""
        out = (self.accepted, self.drafted)
        self.accepted = self.drafted = 0
        return out


class VLLMEngine:
    name = "vllm"

    def __init__(
        self,
        model: str = C.MODEL_ID,
        max_model_len: int = C.MAX_MODEL_LEN,
        max_num_seqs: int = C.ROLLOUTS_PER_STEP,
        gpu_memory_utilization: float = 0.90,
        enable_prefix_caching: bool = True,
        enforce_eager: bool = False,
        seed: int = 0,
        return_logprobs: bool = True,
        speculative_config: dict | None = None,
        **engine_kwargs,
    ):
        import vllm
        from vllm import EngineArgs
        from vllm.v1.engine.llm_engine import LLMEngine

        self.version = vllm.__version__
        self.return_logprobs = return_logprobs
        self.settings = dict(
            model=model,
            max_model_len=max_model_len,
            max_num_seqs=max_num_seqs,
            gpu_memory_utilization=gpu_memory_utilization,
            enable_prefix_caching=enable_prefix_caching,
            enforce_eager=enforce_eager,  # False -> CUDA graphs on
            seed=seed,
            dtype="bfloat16",
            **engine_kwargs,
        )
        self._spec: SpecDecodeCounter | None = None
        if not speculative_config:
            self.engine = LLMEngine.from_engine_args(EngineArgs(**self.settings))
        else:
            if engine_kwargs.get("disable_log_stats"):
                raise ValueError("speculative_config needs vLLM's stats logging; do not set disable_log_stats")
            # The scheduler only reports speculative-decoding stats when stats logging is on
            # (EngineArgs' default); set it explicitly rather than rely on the default.
            self.settings.update(speculative_config=dict(speculative_config), disable_log_stats=False)
            self._spec = SpecDecodeCounter()
            self.engine = LLMEngine.from_engine_args(EngineArgs(**self.settings), stat_loggers=[self._spec.factory])
        self._req_counter = 0

    # ------------------------------------------------------------------ interface
    def generate(self, prompts: list[list[int]], n: int, temperature: float, max_tokens: int) -> RolloutResult:
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind

        params = SamplingParams(
            n=1,
            temperature=temperature,
            top_p=C.ROLLOUT_TOP_P,
            top_k=C.ROLLOUT_TOP_K,
            max_tokens=max_tokens,
            logprobs=0 if self.return_logprobs else None,  # logprob of the sampled token only
            detokenize=False,
            skip_special_tokens=False,
            output_kind=RequestOutputKind.DELTA,
        )
        total = len(prompts) * n
        tokens: dict[str, list[int]] = {}
        lps: dict[str, list[float]] = {}
        finish: dict[str, str] = {}
        order: list[str] = []

        t_start = time.time()
        for i, p in enumerate(prompts):
            for j in range(n):
                rid = f"r{self._req_counter}-{i}-{j}"
                order.append(rid)
                tokens[rid] = []
                lps[rid] = []
                self.engine.add_request(rid, {"prompt_token_ids": p}, params)
        self._req_counter += 1

        logs: list[EngineStepLog] = []
        if self._spec is not None:
            self._spec.reset()  # drop anything counted outside this rollout
        while self.engine.has_unfinished_requests():
            active = self.engine.get_num_unfinished_requests()
            outs = self.engine.step()
            t = time.time()
            emitted = 0
            for out in outs:
                co = out.outputs[0]
                new = list(co.token_ids)
                emitted += len(new)
                tokens[out.request_id].extend(new)
                if self.return_logprobs and co.logprobs:
                    for tok, lp_dict in zip(new, co.logprobs):
                        lps[out.request_id].append(float(lp_dict[tok].logprob))
                if out.finished:
                    finish[out.request_id] = "length" if co.finish_reason == "length" else "stop"
            if emitted:
                accepted, drafted = self._spec.take() if self._spec is not None else (None, None)
                logs.append(EngineStepLog(t=t, active_seqs=active, tokens_emitted=emitted,
                                          tokens_accepted=accepted, tokens_drafted=drafted))
        t_end = time.time()
        if self._spec is not None and logs:  # stats that arrived after the last emitting step
            accepted, drafted = self._spec.take()
            logs[-1].tokens_accepted += accepted
            logs[-1].tokens_drafted += drafted
        if self._spec is not None and self.return_logprobs:
            # A step can emit several tokens per request; each must have come with its logprob.
            assert all(len(lps[rid]) == len(tokens[rid]) for rid in order), "logprobs do not line up with tokens"

        rollouts = [
            Rollout(
                token_ids=tokens[rid],
                finish_reason=finish.get(rid, "stop"),
                logprobs=lps[rid] if self.return_logprobs else None,
            )
            for rid in order
        ]
        assert len(rollouts) == total
        return RolloutResult(
            rollouts=rollouts,
            step_logs=logs,
            t_start=t_start,
            t_end=t_end,
            meta={"engine": self._engine_label(), **{k: v for k, v in self.settings.items() if k != "model"},
                  **({"spec_decode": dict(self._spec.totals)} if self._spec is not None else {})},
        )

    def _engine_label(self) -> str:
        """"vllm-<version>", plus the drafter method when speculative decoding is on."""
        spec = self.settings.get("speculative_config")
        return f"vllm-{self.version}" + (f"+{spec.get('method', 'spec')}" if spec else "")

    def load_weights(self, path: str) -> float:
        t0 = time.time()
        self.engine.collective_rpc("reload_weights", kwargs={"weights_path": path})
        self.engine.reset_prefix_cache()
        return time.time() - t0

    # ------------------------------------------------------------------ extras (not part of the shared interface)
    def prompt_logprobs(self, token_ids: list[int]) -> list[float]:
        """Logprob of each token given its prefix (positions 1..L-1). Used for the weight-sync test."""
        from vllm import SamplingParams

        self.engine.reset_prefix_cache()  # make sure nothing is served from a stale cache
        params = SamplingParams(max_tokens=1, prompt_logprobs=0, detokenize=False, temperature=1.0)
        rid = f"score-{time.time_ns()}"
        self.engine.add_request(rid, {"prompt_token_ids": token_ids}, params)
        result = None
        while self.engine.has_unfinished_requests():
            for out in self.engine.step():
                if out.request_id == rid and out.finished:
                    result = out
        plp = result.prompt_logprobs  # list[None | dict[token -> Logprob]]
        return [float(d[t].logprob) for t, d in zip(token_ids[1:], plp[1:])]

    def score_responses(self, items: list[tuple[list[int], list[int]]]) -> list[tuple[float, int]]:
        """Sum of log p(response | prompt) under the current weights, for many (prompt_ids, resp_ids)
        pairs at once (raw model logprobs, T=1). Returns [(sum_logprob, n_tokens)]. Used for the
        checkpoint-drift measure; not part of the shared interface."""
        from vllm import SamplingParams

        self.engine.reset_prefix_cache()
        params = SamplingParams(max_tokens=1, prompt_logprobs=0, detokenize=False, temperature=1.0)
        base = f"score-{time.time_ns()}"
        for i, (p, r) in enumerate(items):
            self.engine.add_request(f"{base}-{i}", {"prompt_token_ids": list(p) + list(r)}, params)
        out: dict[int, tuple[float, int]] = {}
        while self.engine.has_unfinished_requests():
            for o in self.engine.step():
                if not o.finished:
                    continue
                i = int(o.request_id.rsplit("-", 1)[1])
                p, r = items[i]
                ids = list(p) + list(r)
                plp = o.prompt_logprobs
                s = sum(float(plp[j][ids[j]].logprob) for j in range(len(p), len(ids)))
                out[i] = (s, len(r))
        return [out[i] for i in range(len(items))]
