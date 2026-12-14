# kv-edge-swap-v1

[All versions](../README.md) · [Research summary](../../README.md) · [Results](../../results/archive/kv-edge-swap-v1/grid.csv)

Intervene on a current state or an isolated attention contribution and compare dense edits.

## Source map

| File | Purpose or main definitions |
|---|---|
| [edge.py](edge.py) | A paired causal test of the two components of a frozen 1,000-pair KV readout. |
| [dense.py](dense.py) | Separate same-strength comparisons from descriptive grid maxima. |
| [effects.py](effects.py) | Does the attention intervention add anything to editing the same current state? |
| [report.py](report.py) | Compare on the same eligible prompts, with the upstream definitions of top 1 and 5. |
| [verify.py](verify.py) | Independent checks on attention replacement and official scoring. |

See the [archive conventions](../README.md#how-to-read-the-code) for dependencies, cached inputs and source signatures.

Shared modules include [hlens](../h-lens/src/hlens/), [workspace_lens](../../third_party/jpp_lens/src/workspace_lens/), [lens_evals](../../third_party/jpp_lens/src/lens_evals/).
