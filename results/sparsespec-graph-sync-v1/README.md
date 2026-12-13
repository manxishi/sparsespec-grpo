# Graph weight-sync logits check v1 (superseded by v2)

Run 2026-11-30 UTC from `b448b4e`. Status `failed` because the check also
required graph and eager outputs to equal each other. The sync itself was exact:
after the in-place sync, graph == cold graph and eager == cold eager (gap 0.0).
Graph and eager differ by 0.03–0.08 on padded 20- and 60-token prefills in every
engine, synced or not. `results/sparsespec-graph-sync-v2/` compares like with like
and adds an fp32 reference.
