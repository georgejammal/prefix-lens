# general-pool-v1

[All versions](../README.md) · [Research summary](../../README.md) · [Results](../../results/archive/general-pool-v1/held-out.csv)

Pool all components into a single list with task-balanced ridge regression on general prompts.

## Source map

| File | Purpose or main definitions |
|---|---|
| [main.py](main.py) | Fit two fixed one-list OLMo readers using only the five calibration tasks. |
| [report.py](report.py) | Verify frozen coefficients and calculate matched held-out and arithmetic results. |

See the [archive conventions](../README.md#how-to-read-the-code) for dependencies, cached inputs and source signatures.

Shared modules include [lens_evals](../../third_party/jpp_lens/src/lens_evals/).
