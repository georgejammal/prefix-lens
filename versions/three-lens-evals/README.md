# three-lens-evals

[All versions](../README.md) · [Research summary](../../README.md) · [Results](../../results/archive/swap-review/swap-audit.csv)

Run the older search-based interventions, arithmetic and suppression controls. These predate the pair-only KV reader.

## Source map

| File | Purpose or main definitions |
|---|---|
| [swaps.py](swaps.py) | Site discovery on a clean pass, followed by independent causal interventions. |
| [core.py](core.py) | Fixed checkpoints, residual capture and budget-matched prefix search. |
| [host_memory.py](host_memory.py) | Record peak Linux memory use outside the timing loop when running under Slurm. |
| [node_cache.py](node_cache.py) | Share verified checkpoint shards between workers on the same compute node. |
| [report.py](report.py) | Paired result tables. One item file is committed after its candidate archive. |
| [run.py](run.py) | `main` |
| [tasks.py](tasks.py) | Suppression and arithmetic definitions fixed before evaluation. |

See the [archive conventions](../README.md#how-to-read-the-code) for dependencies, cached inputs and source signatures.

Shared modules include [workspace_lens](../../third_party/jpp_lens/src/workspace_lens/), [lens_evals](../../third_party/jpp_lens/src/lens_evals/).
