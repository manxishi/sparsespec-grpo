"""Background sampler for peak GPU memory (NVML) and host RSS during a rollout.

GPU memory is device-level ``used`` from NVML, so it covers the engine's own worker
process(es). Note that vLLM preallocates ``gpu_memory_utilization`` of the device for
its KV cache, so this measures the budget the engine claimed, not what it touched.
Host RSS sums this process and all its children (the engine runs in a child process).
Both degrade gracefully (None) when pynvml / psutil are missing, e.g. on a laptop.
"""

from __future__ import annotations

import threading
import time


class MemorySampler:
    def __init__(self, gpu_index: int = 0, interval_s: float = 0.5):
        self.gpu_index = gpu_index
        self.interval_s = interval_s
        self.peak_gpu_bytes: int | None = None
        self.peak_rss_bytes: int | None = None
        self.n_samples = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._nvml = None
        self._handle = None
        self._proc = None

    def _setup(self) -> None:
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.gpu_index)
        except Exception:  # noqa: BLE001
            self._nvml = None
        try:
            import psutil

            self._proc = psutil.Process()
        except Exception:  # noqa: BLE001
            self._proc = None

    def sample(self) -> None:
        if self._nvml is not None:
            try:
                used = int(self._nvml.nvmlDeviceGetMemoryInfo(self._handle).used)
                self.peak_gpu_bytes = max(self.peak_gpu_bytes or 0, used)
            except Exception:  # noqa: BLE001
                pass
        if self._proc is not None:
            try:
                rss = self._proc.memory_info().rss
                for c in self._proc.children(recursive=True):
                    try:
                        rss += c.memory_info().rss
                    except Exception:  # noqa: BLE001
                        pass
                self.peak_rss_bytes = max(self.peak_rss_bytes or 0, rss)
            except Exception:  # noqa: BLE001
                pass
        self.n_samples += 1

    def _run(self) -> None:
        while not self._stop.is_set():
            self.sample()
            self._stop.wait(self.interval_s)

    def __enter__(self) -> "MemorySampler":
        self._setup()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        self.sample()

    def summary(self) -> dict:
        gb = lambda b: None if b is None else b / 2**30  # noqa: E731
        return {"mem/gpu_peak_gb": gb(self.peak_gpu_bytes), "mem/host_rss_peak_gb": gb(self.peak_rss_bytes), "mem/n_samples": self.n_samples}
