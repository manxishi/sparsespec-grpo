# Adapter 3 profile: linear host-page scan removed

Code `dd8bffd`, one pinned H100, 64 GiB host RAM, same saved first-batch prompt
IDs/checkpoint/seed/sampling/memory settings as profile v1. The only production
change is constant-time checked host-page allocation/free bookkeeping. Two
agents reviewed that change and the profiling extension before execution;
109 fast tests passed. App `ap-7OYcTp3EHchxAi67oXDDh9`, call
`fc-01M8ND2HGXCR05B995WTDNDRHY`. Final checks found the app stopped with zero
tasks and no running containers.

The profile deliberately stops a partial batch, so these outputs are not a
quality sample set or study benchmark. It completed 30,000 scheduler iterations
in 500.749 s and then discarded the worker. V1 stopped at its 600-second soft
bound after 19,571 iterations and 615.275 s. Different progress and stochastic
trajectories prevent interpreting the wall-time ratio as end-to-end speedup.

| Attributed operation | Original v1 | Fixed v2 |
| --- | ---: | ---: |
| Host pages freed | 46,816 | 70,432 |
| Host-page free method wall time | 255.7827 s | 0.01810 s |
| Speculative restorations | 9 | 14 |
| Total restoration wall time | 256.0128 s | 0.27788 s |
| Slowest single restoration | 42.5091 s | 0.04899 s |
| Total admission wall time | 257.2401 s | 1.86357 s |

The repeated linear membership check is confirmed as a B-side bottleneck, and
its removal eliminates that cost in the measured path. These stage totals are
inclusive: free time is inside restoration, which is inside admission. Timer
and profiling overhead remain; no precise production speedup is claimed.

The original complete sanity's 75,932 log records contain 25 intervals longer
than one second, totaling 452.623 s. Its ten largest intervals total 352.076 s.
The first profile directly measured the slow host-free path; the second directly
measures its replacement. The exact cost saving for a complete batch requires
another complete run.

## Remaining limits

Peak live requests remained 19. V2 offloaded and restored 70,432 pages, with
14 speculative restorations. It spent 401.197 s in model submission, 21.559 s
preparing inputs, 21.816 s registering attention metadata, 4.764 s submitting
sampling, and 36.879 s in request updates/waits. Rejection's 7.749 s is nested
inside updates. Model submission is a host wall-time bucket, not pure GPU
compute; async work can be attributed to later waits. The eager implementation
and limited concurrency remain separate performance concerns.

A subsequent source review found a **preexisting selected-page relocation
defect**: the upstream converter assumes ordered selections, while sparse
top-k returns unsorted IDs. Both v1 and v2 still use that old conversion; this
profile establishes only the host-free improvement. Its acceptance and partial
outputs must not be used for research conclusions. Adapter 4 corrects relocation
and adds targeted selected-identity checks, recorded separately.

Raw remote `meta.json` and `profile_iterations.jsonl.gz` are preserved unchanged.
