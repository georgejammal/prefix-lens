# projection-timing

[All versions](../README.md) · [Research summary](../../README.md) · [Results](../../results/latency.csv)

Inspect the separate forward-pass timing reference. Use the matched L40S table for final latency claims.

## Source map

| File | Purpose or main definitions |
|---|---|
| [benchmark_forward.py](benchmark_forward.py) | Compare full-prefix prefill with decoding the same final prefix token from a fresh cache. |

See the [archive conventions](../README.md#how-to-read-the-code) for dependencies, cached inputs and source signatures.

Shared modules include [hlens](../h-lens/src/hlens/).
