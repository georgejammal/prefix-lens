# l40s-depth-latency

[All versions](../README.md) · [Research summary](../../README.md) · [Results](../../results/latency.csv)

Measure paired synchronous overhead for seven and all intermediate layers and the KV reader.

## Source map

| File | Purpose or main definitions |
|---|---|
| [bench.py](bench.py) | Synchronous, paired one-token Qwen and OLMo timing. No model training. |
| [olmo.json](olmo.json) | Saved configuration or benchmark inputs |
| [qwen.json](qwen.json) | Saved configuration or benchmark inputs |
| [summary.py](summary.py) | Summarize matched latencies, excluding prefill and warmup. |

See the [archive conventions](../README.md#how-to-read-the-code) for dependencies, cached inputs and source signatures.

Shared modules include [hlens](../h-lens/src/hlens/).
