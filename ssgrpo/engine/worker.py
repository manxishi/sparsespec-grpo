"""Run an Engine in its own process (own GPU) and talk to it over a multiprocessing pipe.

The trainer only ever sees ``EngineClient``, which implements the shared
Engine interface. The SparseSpec arm swaps the engine factory and nothing else.

    client = EngineClient("ssgrpo.engine.vllm_engine:VLLMEngine", gpu="0", max_num_seqs=128)
    result = client.generate(prompts, n=8, temperature=1.0, max_tokens=16384)
    client.load_weights("/tmp/sync")
"""

from __future__ import annotations

import atexit
import importlib
import multiprocessing as mp
import os
import traceback

from ssgrpo.engine.interface import RolloutResult


def _worker_main(conn, factory: str, kwargs: dict) -> None:
    try:
        mod, cls = factory.split(":")
        engine = getattr(importlib.import_module(mod), cls)(**kwargs)
        conn.send(("ready", {"name": getattr(engine, "name", cls), "version": getattr(engine, "version", "?")}))
    except Exception:  # noqa: BLE001
        conn.send(("err", traceback.format_exc()))
        return
    while True:
        try:
            method, args, kw = conn.recv()
        except EOFError:
            break
        if method == "__close__":
            break
        try:
            conn.send(("ok", getattr(engine, method)(*args, **kw)))
        except Exception:  # noqa: BLE001
            conn.send(("err", traceback.format_exc()))


class EngineClient:
    def __init__(self, factory: str, gpu: str = "0", **engine_kwargs):
        ctx = mp.get_context("spawn")
        self.conn, child = ctx.Pipe()
        old = os.environ.get("CUDA_VISIBLE_DEVICES")
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu  # inherited by the spawned child only
        try:
            self.proc = ctx.Process(target=_worker_main, args=(child, factory, engine_kwargs), daemon=False)
            self.proc.start()
        finally:
            if old is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = old
        self._closed = False
        # The worker is a non-daemon process (it must be able to spawn vLLM's own
        # subprocesses). Without this hook, multiprocessing's exit handler would wait
        # on it forever after an exception and keep the container (and its GPUs) alive.
        atexit.register(self.close)
        status, info = self.conn.recv()
        if status != "ready":
            self.close()
            raise RuntimeError(f"engine worker failed to start:\n{info}")
        self.info = info

    def _call(self, method: str, *args, **kw):
        self.conn.send((method, args, kw))
        status, res = self.conn.recv()
        if status != "ok":
            raise RuntimeError(f"engine.{method} failed:\n{res}")
        return res

    # shared interface
    def generate(self, prompts: list[list[int]], n: int, temperature: float, max_tokens: int) -> RolloutResult:
        return self._call("generate", prompts, n, temperature, max_tokens)

    def load_weights(self, path: str) -> float:
        return self._call("load_weights", path)

    # extras
    def call(self, method: str, *args, **kw):
        return self._call(method, *args, **kw)

    def close(self, timeout: float = 30.0) -> None:
        """Idempotent. Asks the worker to exit; kills it if it doesn't (vLLM's own subprocesses end with the container)."""
        if getattr(self, "_closed", True):
            return
        self._closed = True
        try:
            self.conn.send(("__close__", (), {}))
        except Exception:  # noqa: BLE001
            pass
        self.proc.join(timeout=timeout)
        if self.proc.is_alive():
            self.proc.kill()
            self.proc.join(timeout=10)
