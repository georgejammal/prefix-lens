# live-readout

[All versions](../README.md) · [Research summary](../../README.md) · [Results](../../results/archive/Qwen-multiway-readout/row5-sweep-scores.csv)

Overlap the earlier residual-state search with generation using cached features and a separate readout worker. Its timing protocol differs from the KV runs.

## Source map

| File | Purpose or main definitions |
|---|---|
| [live.py](live.py) | Asynchronous J++ top-ten unions for a single causal generation stream. |
| [bench.py](bench.py) | Paired latency/availability measurements on identical greedy cached generation. |
| [prefix_recipes.py](prefix_recipes.py) | Reproduce the seeded prefix sweep while reusing length-independent draws. |
| [start.py](start.py) | Load Qwen once, keeping the fourth GPU free for the readout worker. |
| [summarize.py](summarize.py) | Render paired latency comparisons from completed, synchronized requests. |

See the [archive conventions](../README.md#how-to-read-the-code) for dependencies, cached inputs and source signatures.

Shared modules include [hlens](../h-lens/src/hlens/), [workspace_lens](../../third_party/jpp_lens/src/workspace_lens/).
