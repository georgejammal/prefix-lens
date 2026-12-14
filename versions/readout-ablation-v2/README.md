# readout-ablation-v2

[All versions](../README.md) · [Research summary](../../README.md) · [Results](../../results/archive/Targeted-readout-search/ablation-scores.csv)

Separate temporal, spatial and joint mixtures and vary the maximum arity from one to six.

## Source map

| File | Purpose or main definitions |
|---|---|
| [search.py](search.py) | Starting point. `sums`, `Ranker`, `extensions`, `pack`, `evaluate` |
| [collect.py](collect.py) | Capture only the visible prefix. Keep the original archived current-token controls. |
| [fused_ranks.py](fused_ranks.py) | Exact FP32 vocabulary scan with no materialized mixture-by-vocabulary tensor. |
| [live_latency.py](live_latency.py) | Paired cached greedy generation with concurrent, bounded readout work. |
| [olmo.json](olmo.json) | Saved configuration or benchmark inputs |
| [qwen.json](qwen.json) | Saved configuration or benchmark inputs |
| [report.py](report.py) | `save`, `records`, `main` |
| [score.py](score.py) | Score both lenses and both depth schedules from one frozen prefix capture. |
| [settings.py](settings.py) | `schedules` |

See the [archive conventions](../README.md#how-to-read-the-code) for dependencies, cached inputs and source signatures.

Shared modules include [hlens](../h-lens/src/hlens/), [workspace_lens](../../third_party/jpp_lens/src/workspace_lens/).
