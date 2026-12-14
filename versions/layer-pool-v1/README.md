# layer-pool-v1

[All versions](../README.md) · [Research summary](../../README.md) · [Results](../../results/archive/layer-pool-v1/held-out.csv)

Fit independent coefficients for each layer. The seven-layer and 31-layer variants share fits for common layers.

## Source map

| File | Purpose or main definitions |
|---|---|
| [worker.py](worker.py) | One readout per layer. Reuse the exact development design matrices from general-pool-v1. |
| [report.py](report.py) | Validate every saved output against the frozen plan and compute paired results. |

See the [archive conventions](../README.md#how-to-read-the-code) for dependencies, cached inputs and source signatures.
