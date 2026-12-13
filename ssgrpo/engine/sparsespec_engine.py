"""Single-GPU SparseSpec adapter. Heavy dependencies are imported only on use.

Uses the pinned upstream model and scheduler at the baseline's settings: CUDA
graphs, upstream's asynchronous CPU scheduling, and a KV pool large enough for
every request of a rollout to run at once (``results/sparsespec-upstream-ref-v1``
measures what each setting is worth). Acceptance counts include every verified
draft proposal; emitted-token counts include only committed output before
EOS/the length cap.
"""

from __future__ import annotations

import gc
import json
import math
import time
from pathlib import Path

from ssgrpo import config as C
from ssgrpo.engine.interface import EngineStepLog, Rollout, RolloutResult
from ssgrpo.engine.sparsespec_build import PATCH_VERSION, SPARSESPEC_COMMIT
from ssgrpo.engine.sparsespec_memory import _BoundedAdmission, _CheckedHostPages, warmup_index_conversion
from ssgrpo.engine.sparsespec_relocation import _RelocatableSelection


DUMMY_TOKEN = -233  # upstream's async placeholder for a token still on the GPU
# The adapter-4 mode (eager, synchronous, full-cap reservations, 14 GiB pool) that the
# diagnostics before 2026-11-30 were written for and measured.
LEGACY_KWARGS = {"kv_capacity": 131072, "cuda_graphs": False, "async_cpu": False, "reserve": "cap"}


def trim_response(token_ids: list[int], max_tokens: int, eos_ids: set[int]) -> tuple[list[int], str | None]:
    """Clip committed response tokens, preserving the first EOS (even at the cap)."""
    clipped = token_ids[:max_tokens]
    for i, token in enumerate(clipped):
        if token in eos_ids:
            return clipped[:i + 1], "stop"
    return clipped, "length" if len(clipped) == max_tokens else None


class _TrackingScheduler:
    """Mixin over upstream schedulers; no CUDA imports needed to test bookkeeping."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.logs: list[EngineStepLog] = []
        self._unfinished = kwargs["num_requests"]
        self._round_active = self._unfinished
        self._committed: dict[int, int] = {}
        self._finished: set[int] = set()
        self._stop_ids = set(self.eos_token_id)
        self._emitted = self._accepted = self._drafted = 0

    def is_request_complete(self, request, check_idx=-1) -> bool:
        # Upstream passes -2 under async scheduling, where the newest NORMAL token
        # is a placeholder. Committed tokens are tracked here instead of by index.
        if check_idx != (-2 if self.async_on else -1):
            raise RuntimeError(f"Unexpected completion check index {check_idx}")
        status = request.status.name
        if status == "DRAFT" or (status == "VERIFY" and self.async_on):
            return False  # Not verified yet (async verification lands in STALL).
        if status not in ("NORMAL", "VERIFY") and not (status == "STALL" and self.async_on):
            raise RuntimeError(f"Unexpected request state: {request.status}")
        if request.request_id in self._finished:
            return True
        end = len(request.token_ids)
        if self.async_on and status == "NORMAL":
            if end <= request.len_input or request.token_ids[-1] != DUMMY_TOKEN:
                # Not a commit point: still prefilling, or upstream's prepare-time
                # assert on a request that was parked while its placeholder was
                # filled. That token is fed once more (as upstream does) and
                # committed by the next update, which appends a new placeholder.
                return False
            end -= 1  # sampled on the GPU, not yet copied back; commit it next iteration
        previous = self._committed.get(request.request_id, 0)
        if end - request.len_input < previous:
            raise RuntimeError("Committed response length decreased")
        # Previously committed tokens have already been checked. Scanning the
        # entire growing response on every decode step would be quadratic.
        suffix = list(request.token_ids[request.len_input + previous:min(end, request.len_input + request.len_output)])
        if any(token < 0 for token in suffix):
            raise RuntimeError("An unresolved placeholder token reached committed output")
        accepted_suffix, reason = trim_response(suffix, request.len_output - previous, self._stop_ids)
        committed = previous + len(accepted_suffix)
        self._emitted += len(accepted_suffix)
        self._committed[request.request_id] = committed
        if reason is not None:
            del request.token_ids[request.len_input + committed:]
            request.finish_reason = reason
            if request.request_id not in self._finished:
                self._finished.add(request.request_id)
                self._unfinished -= 1
            return True
        return False

    def log_throughput_metrics(self, *counts) -> None:
        # SpecScheduler passes (proposed, accepted_drafts, emitted_with_bonus).
        # BaseScheduler passes an input-token count, which includes prefill and
        # must not be mistaken for emitted response tokens.
        if len(counts) == 3:
            drafted, accepted, _ = counts
            if not 0 <= accepted <= drafted:
                raise RuntimeError(f"Invalid acceptance counts: {counts}")
            self._drafted += int(drafted)
            self._accepted += int(accepted)

    def update_requests(self, *args, **kwargs):
        import torch

        # Upstream's selected-index update uses raw pointers collected before
        # completed requests retire. Retain their buffers until that kernel has
        # finished, then release pages before the next admission step.
        held = [r.kv_cache_ptr for r in self.active_requests]
        completed = None
        try:
            completed = super().update_requests(*args, **kwargs)
            return completed
        finally:
            if completed is None or completed:
                torch.cuda.current_stream().synchronize()
            held.clear()

    def log_performance_metrics(self, elapsed) -> None:
        self.logs.append(EngineStepLog(time.time(), self._round_active, self._emitted,
                                       self._accepted, self._drafted))
        self._round_active = self._unfinished
        self._emitted = self._accepted = self._drafted = 0


class SparseSpecEngine:
    name = "sparsespec"
    version = f"{SPARSESPEC_COMMIT[:12]}-patch{PATCH_VERSION}-adapter5"

    def __init__(self, model: str = C.MODEL_ID, revision: str | None = None, *,
                 seed: int = 0, max_num_seqs: int = C.ROLLOUTS_PER_STEP,
                 max_model_len: int = C.MAX_MODEL_LEN, kv_cache: str = "sparse",
                 draft_length: int = 8, kv_capacity: int = 524288,
                 chunk_size: int = 256, budget_ratio: float = 0.05,
                 num_min_budget: int = 128, weight_sync: str = "reload",
                 cuda_graphs: bool = True, async_cpu: bool = True, reserve: str = "none"):
        """kv_capacity is in tokens (pages). The default 524,288 is 56 GiB of GPU KV
        for Qwen3-1.7B, sized so peak GPU memory stays under vLLM's at
        gpu_memory_utilization=0.90. Upstream also pins 1.5x that on the host, which
        the pinned allocator rounds up to 128 GiB (about 160 GiB of host RSS).
        weight_sync="inplace" keeps the pool and its CUDA graphs across a sync;
        "reload" rebuilds both.
        reserve="cap" restores the old admission rule (reserve every live request's
        full output cap), which cannot run out of KV memory but limits concurrency;
        "none" admits like upstream and raises if GPU and host KV are both exhausted."""
        import random

        import numpy as np
        import torch
        from transformers import AutoTokenizer

        if kv_cache not in ("sparse", "full", "streaming"):
            raise ValueError(f"Unknown cache mode: {kv_cache}")
        if weight_sync not in ("reload", "inplace"):
            raise ValueError(f"Unknown weight synchronization mode: {weight_sync}")
        if reserve not in ("none", "cap"):
            raise ValueError(f"Unknown admission reservation policy: {reserve}")
        if not 1 <= max_num_seqs < 4096 or max_model_len < 2:
            raise ValueError("Invalid sequence/model-length limits")
        if not 1 <= draft_length <= 8 or not 1 <= chunk_size <= 8192:
            raise ValueError("Draft length must be 1..8; chunk size must be 1..8192")
        if kv_capacity <= 2 * chunk_size or not 0 < budget_ratio <= 1 or num_min_budget < 1:
            raise ValueError("Invalid KV capacity or draft budget")
        if max_num_seqs * (draft_length + 1) + chunk_size > 32768:
            raise ValueError("Batch/prefill sizes exceed upstream input metadata capacity")
        if kv_cache != "full":
            # The 256K-token verification buffer bounds the KV of requests verifying
            # in ONE iteration, not the pool; _BoundedAdmission checks it per iteration.
            if max(math.ceil(max_model_len * budget_ratio), num_min_budget) >= 6 * 1024:
                raise ValueError("Draft token budget exceeds upstream selected-cache capacity")
            draft_bound = math.ceil(kv_capacity * budget_ratio) + max_num_seqs * (num_min_budget + draft_length + 2)
            if min(kv_capacity, draft_bound) >= 128 * 1024:
                raise ValueError("Draft cache metadata could exceed its fixed capacity")
        self.seed, self.max_num_seqs, self.max_model_len = seed, max_num_seqs, max_model_len
        self.kv_cache, self.draft_length, self.kv_capacity = kv_cache, draft_length, kv_capacity
        self.chunk_size, self.budget_ratio, self.num_min_budget = chunk_size, budget_ratio, num_min_budget
        self.weight_sync = weight_sync
        self.cuda_graphs, self.async_cpu, self.reserve = bool(cuda_graphs), bool(async_cpu), reserve
        self.model_id, self.revision = str(model), revision
        self.local_path = self._resolve(model, revision)
        self.hf_config = self._config(self.local_path)
        if max_model_len > self.hf_config["max_position_embeddings"]:
            raise ValueError("Requested context exceeds checkpoint's position limit")
        self.tokenizer = AutoTokenizer.from_pretrained(self.local_path)
        vocab = self.tokenizer.get_vocab()
        self.eos_ids = {vocab[t] for t in ("<|im_end|>", "<|endoftext|>") if t in vocab}
        if len(self.eos_ids) != 2:
            raise ValueError("Qwen3 stop tokens are missing")
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        self._failed = False
        self._last_sync = None
        self._model = self._load_model(self.local_path, "cuda:0")
        self._pool = self._cache_class = self._wrapped = None
        self._setup_pool()
        if self.kv_cache != "full":
            warmup_index_conversion()

    @staticmethod
    def _resolve(model: str, revision: str | None) -> str:
        path = Path(model)
        if path.is_dir():
            if revision is not None:
                raise ValueError("A revision cannot be applied to a local checkpoint directory")
            return str(path.resolve())
        from huggingface_hub import snapshot_download

        return snapshot_download(repo_id=str(model), revision=revision,
                                 allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])

    @staticmethod
    def _config(path: str) -> dict:
        cfg = json.loads((Path(path) / "config.json").read_text())
        if cfg.get("model_type") != "qwen3":
            raise ValueError("This adapter is validated only for Qwen3")
        return cfg

    @staticmethod
    def _load_model(path: str, device: str):
        import torch
        from serve.model.model import Transformer

        # Upstream builds the model on the CPU with random weights, loads the checkpoint
        # over them and then builds its merged projections the same way. With strict=True
        # every Linear/Embedding weight is overwritten, so the random initialisation
        # (seconds of CPU time per load, paid on every weight sync) is skipped.
        saved = torch.nn.Linear.reset_parameters, torch.nn.Embedding.reset_parameters
        torch.nn.Linear.reset_parameters = torch.nn.Embedding.reset_parameters = lambda self: None
        try:
            model = Transformer.from_pretrained(path, device=device, dtype=torch.bfloat16, strict=True)
        finally:
            torch.nn.Linear.reset_parameters, torch.nn.Embedding.reset_parameters = saved
        if any(layer.self_attn.q_norm is None or layer.self_attn.k_norm is None for layer in model.layers):
            raise RuntimeError("Qwen3 query/key normalization was not loaded")
        return model

    def _spec_args(self) -> dict:
        return {"spec_stride": self.draft_length, "budget_ratio": self.budget_ratio,
                "num_min_budget": self.num_min_budget, "num_sink_tokens": 4,
                "max_batch_size": self.max_num_seqs}

    def _new_pool(self, mode: str, capacity: int):
        import torch
        from serve.model.model import KVPool
        from serve.request.kv_cache_ptr.base import FullCachePtr
        from serve.request.kv_cache_ptr.pillar import PillarCachePtr
        from serve.request.kv_cache_ptr.streaming import StreamingCachePtr

        parent = {"full": FullCachePtr, "sparse": PillarCachePtr, "streaming": StreamingCachePtr}[mode]
        # Upstream stores buffers and initialization flags on classes. Each pool
        # gets its own class, so cold loads/reloads cannot inherit stale caches.
        # Upstream dispatch also checks cls.__name__; preserve it while keeping
        # per-pool buffers and initialization state isolated.
        bases = (parent,) if mode == "full" else (_RelocatableSelection, parent)
        cache = type(parent.__name__, bases, {"_INITIALIZED": 0})
        cfg = self._model.config
        cache.initialize_class_metadata(dtype=torch.bfloat16, head_dim=cfg.head_dim,
            num_qo_heads=cfg.num_qo_heads, num_kv_heads=cfg.num_kv_heads,
            num_layers=cfg.num_layers, capacity=capacity, device="cuda:0",
            max_batch_size=self.max_num_seqs, spec_cache_args=self._spec_args())
        class CheckedKVPool(_CheckedHostPages, KVPool):
            pass

        pool = CheckedKVPool(cfg, capacity=capacity, device="cuda:0", kv_cache_class=cache,
                             dtype=torch.bfloat16, page_size=1)
        return pool, cache

    def _setup_pool(self) -> None:
        from serve.model.graph_model import CUDAGraphModelWrapper

        self._pool, self._cache_class = self._new_pool(self.kv_cache, self.kv_capacity)
        self._model.attach_kv_pool(self._pool)
        self._wrapped = CUDAGraphModelWrapper(self._model)
        if self.cuda_graphs:
            self._capture_graphs()

    def _capture_graphs(self) -> None:
        """Capture upstream's CUDA graphs against this pool's own cache class.

        Upstream's capture tests the cache class by identity and reads the base
        class's draft-index buffer; each pool here has its own subclass. Capture
        feeds random dummy tokens, so the RNG state is restored afterwards: capture
        itself does not shift the sampled stream. (Graph replay still does, because
        the sampler draws noise at the padded graph batch size.) Upstream ignores
        the size arguments and captures input-token batch sizes 1..640, skipping any
        that need more KV pages than the pool has; skipped sizes run eagerly.
        """
        import torch
        from serve.model import graph_model

        base = graph_model.PillarCachePtr
        cpu_state, gpu_state = torch.get_rng_state(), torch.cuda.get_rng_state(0)
        if issubclass(self._cache_class, base):
            graph_model.PillarCachePtr = self._cache_class
        try:
            # Same call as upstream's serve/run.py; it sets max_padded_ratio, without
            # which no captured size is ever selected.
            self._wrapped.eager_cuda_graph_mode(max_batch_size=int(self.max_num_seqs * 2.5),
                                                num_cuda_graphs=14, max_padded_ratio=1)
        finally:
            graph_model.PillarCachePtr = base
            torch.cuda.synchronize()
            torch.set_rng_state(cpu_state)
            torch.cuda.set_rng_state(gpu_state, 0)
        if self._pool.num_free_pages != self._pool.capacity or self._pool.phase != 0:
            raise RuntimeError("Graph capture left KV pool state behind")

    def _scheduler_args(self, n_requests: int, temperature: float, *, async_cpu: bool | None = None) -> dict:
        return {**self._spec_args(), "num_requests": n_requests, "model_name": self.local_path,
                "tp_ranks": 1, "kv_cache": self.kv_cache, "eos_token_id": sorted(self.eos_ids),
                "admit_policy": "offloading", "batch_policy": "greedy",
                "async_cpu": self.async_cpu if async_cpu is None else async_cpu,
                "enable_cuda_graph": self.cuda_graphs, "chunk_size": self.chunk_size,
                "temperature": temperature, "enable_wandb": False,
                "enable_torch_profiler": False, "profiler_result_dir": None,
                "trace_name": "ssgrpo"}

    def generate(self, prompts: list[list[int]], n: int, temperature: float,
                 max_tokens: int) -> RolloutResult:
        import torch
        from serve.request.request import Request
        from serve.scheduler.scheduler import BaseScheduler
        from serve.scheduler.spec_scheduler import SpecScheduler

        if self._failed:
            raise RuntimeError("Engine state is invalid after an earlier error; reload weights first")
        if n < 1 or max_tokens < 1 or not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Need positive sample count, token cap and finite temperature")
        if any(not p or any(type(t) is not int or not 0 <= t < self.hf_config["vocab_size"] for t in p) for p in prompts):
            raise ValueError("Prompts must contain valid, nonempty token-id lists")
        longest = max(map(len, prompts), default=0)
        if longest + max_tokens > self.max_model_len:
            raise ValueError("Prompt plus response cap exceeds max_model_len")
        if longest + max_tokens + self.draft_length + 1 > self.hf_config["max_position_embeddings"]:
            raise ValueError("Draft verification would exceed checkpoint's position limit")
        if longest + max_tokens + self.draft_length + 1 >= self.kv_capacity:
            raise ValueError("KV pool must hold at least one complete response plus draft headroom")
        t_start = time.time()
        if not prompts:
            return RolloutResult([], t_start=t_start, t_end=time.time(), meta=self._metadata())
        scheduler_type = type("LoggedScheduler", (_TrackingScheduler, _BoundedAdmission,
                              BaseScheduler if self.kv_cache == "full" else SpecScheduler),
                              {"reserve_full_cap": self.reserve == "cap"})
        requests = [Request(list(p), desired_output_length=max_tokens) for p in prompts for _ in range(n)]
        scheduler = scheduler_type(self._pool, self._wrapped,
                                   **self._scheduler_args(len(requests), temperature))
        graph_before = self._graph_tokens()
        try:
            with torch.inference_mode():
                completed = scheduler.run(requests)
            torch.cuda.synchronize()
            rollouts = [Rollout(list(r.token_ids[r.len_input:]), r.finish_reason) for r in completed]
            if any(token < 0 for r in rollouts for token in r.token_ids):
                raise RuntimeError("A placeholder token survived in returned output")
            if sum(log.tokens_emitted for log in scheduler.logs) != sum(len(r.token_ids) for r in rollouts):
                raise RuntimeError("Engine logs do not match committed output")
            if (self._pool.num_free_pages != self._pool.capacity
                    or len(self._pool._free_cpu) != self._pool._MAX_CPU_CAPACITY
                    or not all(self._pool._host_page_free)):
                raise RuntimeError("KV pages leaked after generation")
            graph_after = self._graph_tokens()
            # Forward input tokens that ran through a captured CUDA graph in this call.
            graph_use = {key: graph_after[key] - graph_before[key] for key in graph_after}
            return RolloutResult(rollouts, scheduler.logs, t_start, time.time(),
                                 {**self._metadata(), "admission": scheduler.admission_stats,
                                  "graph_tokens": graph_use})
        except Exception:
            self._failed = True
            raise

    def _graph_tokens(self) -> dict:
        w = self._wrapped
        return {"total": int(w.num_total_tokens), "captured": int(w.num_captured_tokens),
                "padded": int(w.num_padded_tokens)}

    def _metadata(self) -> dict:
        return {"engine": f"{self.name}-{self.version}", "model": self.model_id,
                "revision": self.revision, "seed": self.seed, "kv_cache": self.kv_cache,
                "draft_length": self.draft_length, "kv_capacity": self.kv_capacity,
                "budget_ratio": self.budget_ratio, "num_min_budget": self.num_min_budget,
                "max_num_seqs": self.max_num_seqs, "chunk_size": self.chunk_size,
                "max_model_len": self.max_model_len,
                "kv_gpu_bytes": self._pool._physical_mem_gpu.numel() * self._pool._physical_mem_gpu.element_size(),
                "kv_host_bytes": self._pool._physical_mem_cpu.numel() * self._pool._physical_mem_cpu.element_size(),
                "prefix_caching": False, "cuda_graphs": self.cuda_graphs, "async_cpu": self.async_cpu,
                "graph_sizes": [int(size) for size in (self._wrapped.captured_bsz
                                                       if self._wrapped.captured_bsz is not None else [])],
                "admission_policy": "bounded-lifo-v2", "reserve": self.reserve,
                "weight_sync": self.weight_sync, "last_weight_sync": self._last_sync,
                "host_page_freelist": "checked-byteflags-v1",
                "selected_page_relocation": "identity-map-v1" if self.kv_cache != "full" else None,
                "offload_index_jit_warmed": self.kv_cache != "full",
                "log_unit": "scheduler iteration; proposals counted on verification",
                "acceptance_scope": "all verified proposals, including any beyond output EOS/cap"}

    def prompt_logprobs(self, token_ids: list[int]) -> list[float]:
        """Actual SparseSpec full-attention model logprobs for positions 1..L-1."""
        import torch
        from serve.model.graph_model import CUDAGraphModelWrapper
        from serve.request.kv_cache_ptr.base import FullCachePtr
        from serve.request.request import Request
        from serve.scheduler.scheduler import BaseScheduler

        if self._failed:
            raise RuntimeError("Reload weights before scoring after an engine error")
        if len(token_ids) < 2:
            return []
        if len(token_ids) > self.max_model_len or any(type(t) is not int or not 0 <= t < self.hf_config["vocab_size"] for t in token_ids):
            raise ValueError("Invalid scoring token ids or context length")
        original_pool = self._pool
        pool, cache = self._new_pool("full", len(token_ids) + 16)
        req = Request(token_ids[:-1], desired_output_length=1)
        req.kv_cache_ptr = FullCachePtr(pool)
        req.request_id = 0

        class ScoringScheduler(BaseScheduler):
            def is_request_complete(self, request, check_idx=-1):
                return False  # Input text may itself contain EOS; it is not generated output.

        values = []
        try:
            self._model.attach_kv_pool(pool)
            wrapped = CUDAGraphModelWrapper(self._model)
            # Scoring drives single eager forwards by hand; it never uses the async loop.
            scheduler = ScoringScheduler(pool, wrapped, **self._scheduler_args(1, C.ROLLOUT_TEMPERATURE, async_cpu=False))
            scheduler.active_requests = [req]
            with torch.inference_mode():
                for start in range(0, len(token_ids) - 1, self.chunk_size):
                    host, device = scheduler.prepare_forward_inputs()
                    wrapped.register_input(**device)
                    logits = wrapped(**device).float()
                    targets = torch.tensor(token_ids[start + 1:start + 1 + logits.shape[0]], device="cuda:0")
                    lp = torch.log_softmax(logits, dim=-1).gather(1, targets[:, None]).squeeze(1)
                    values.extend(lp.tolist())
                    pool.step()
            return values
        finally:
            torch.cuda.synchronize()
            req.retire()
            self._model.attach_kv_pool(original_pool)

    def _release_cache(self) -> None:
        import torch

        torch.cuda.synchronize()
        self._model.attach_kv_pool(None)
        self._wrapped = self._pool = self._cache_class = None
        gc.collect()
        torch.cuda.empty_cache()

    def load_weights(self, path: str) -> float:
        """Reload from disk, or copy a strictly loaded/merged CPU model in place."""
        import torch

        started = time.time()
        local = self._resolve(path, None)
        cfg = self._config(local)
        keys = ("hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "head_dim", "vocab_size", "intermediate_size", "rope_theta", "rms_norm_eps", "tie_word_embeddings")
        if any(cfg.get(k) != self.hf_config.get(k) for k in keys):
            raise ValueError("Weight reload must preserve model architecture")
        candidate = self._load_model(local, "cpu")
        loaded = time.time()
        target = self._model.state_dict()
        source = candidate.state_dict()
        if target.keys() != source.keys() or any(target[k].shape != source[k].shape for k in target):
            raise ValueError("Merged checkpoint keys/shapes do not match the running model")
        # In-place sync keeps the pool and its captured CUDA graphs: the graphs read
        # the same parameter tensors, and with every page free no KV computed under
        # the old weights can be reused. After an error the pool is rebuilt instead.
        keep_pool = (self.weight_sync == "inplace" and not self._failed and self._pool is not None
                     and self._pool.num_free_pages == self._pool.capacity
                     and len(self._pool._free_cpu) == self._pool._MAX_CPU_CAPACITY)
        self._failed = True  # A partially failed copy must never be used for generation.
        if not keep_pool:
            self._release_cache()
        torch.cuda.synchronize()
        if self.weight_sync == "inplace":
            self._model.load_state_dict(source, strict=True, assign=False)
        else:
            self._model = candidate.to(device="cuda:0")
        del source, target, candidate
        self.local_path, self.model_id, self.revision = local, local, None
        if not keep_pool:
            self._setup_pool()
        torch.cuda.synchronize()
        self._failed = False
        self._last_sync = {"mode": self.weight_sync, "pool_kept": keep_pool, "load_checkpoint_s": loaded - started,
                           "copy_and_setup_s": time.time() - loaded, "total_s": time.time() - started}
        return time.time() - started
