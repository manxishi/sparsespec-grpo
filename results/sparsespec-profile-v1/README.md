# Baseline stage profile: host-page free scan confirmed

Code `b334c15`, same first-batch prompt IDs/checkpoint/seed/sampling/default
memory settings as `sparsespec-sanity-seed0-v1`. One pinned H100, 64 GiB host
RAM, no retries. Both agents reviewed the instrumentation before execution;
104 fast tests passed. App `ap-HA3ZA1Q6m2F3zc2etiWERx`, call
`fc-01M8NC09XQMP17PRDMS610RXW8`.

This is an intentionally interrupted batch, **not a valid sample set, quality
test or research timing comparison**. The 600-second soft bound is checked
after each complete scheduler iteration. The profile stopped at 615.275 s
after 19,571 iterations, while 105 responses were unfinished; the disposable
worker was closed. The 900-second Modal timeout was the hard bound. Final
checks found the app stopped with zero tasks and no running containers.

| Inclusive host wall-time stage | Calls | Seconds |
| --- | ---: | ---: |
| Admission (includes restoration and offload) | 19,571 | 257.240 |
| Restoration (inside admission) | 9 | 256.013 |
| Free one host page (inside restoration) | 46,816 | 255.783 |
| Offload (inside admission) | 59 chunks | 0.157 |
| Model submission | 19,571 | 286.443 |
| Input preparation | 19,571 | 15.505 |
| Attention-metadata registration | 19,571 | 15.924 |
| Sampling submission | 19,571 | 3.450 |
| Request updates/waits (includes rejection) | 19,571 | 26.274 |
| Rejection (inside updates) | 19,334 | 5.664 |

Nested rows must not be added together. GPU operations are asynchronous;
host wall time can charge work to a later synchronization. CPU and CUDA
profiling windows also perturb execution. These are attribution diagnostics.

**The host-free bottleneck is measured, not speculative.** Upstream
`KVPool.free_page_cpu` contains a linear `idx not in self._free_cpu` check
before each append. This pool has 196,608 host pages. Restoring thousands of
pages repeatedly scans that large array. The method does not submit CUDA
operations, so its roughly 255.8 seconds is CPU bookkeeping. It accounts for
almost all measured restoration time and about 41.6% of the profile wall time.
The longest single restoration took 42.509 s. This directly explains long
pauses in this profile, without establishing their exact contribution to the
earlier full run.

There were 57,116 offloaded pages and 46,816 restored pages, 13 parking events,
nine speculative restorations and a peak of 19 live requests. Pages remain
allocated at the deliberate interruption; the process is discarded, so page
recovery is not a pass criterion for this partial run. The separate pressure
tests and complete sanity check test full recovery.

The early 16-iteration Torch profile records 133.188 ms self CPU operator time
and 62.363 ms self CUDA operator time. Kernel-launch/dispatch calls are visible,
as expected for eager execution. These totals are not device utilization, do
not include all Python time, and do not quantify what CUDA graphs would save.
The two cProfile windows characterize early and post-offload execution; they
do not necessarily enclose restoration itself. The global stage timers do.

Analysis of the previous uninstrumented full-run logs also finds 352.076 s in
its ten largest intervals, with individual pauses of 24–45 s. Those log rows
alone do not identify a cause; the stage profile above supplies direct evidence
for the host-free path. Limited concurrency/memory and many eager model passes
remain separate performance issues even after this bookkeeping is fixed.

`meta.json` and `profile_iterations.jsonl.gz` are unmodified remote outputs.
The latter contains bounded per-iteration timing/state observations, not shared
engine logs or research samples. No production behavior changed in this run.
