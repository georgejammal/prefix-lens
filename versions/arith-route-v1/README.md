# arith-route-v1

[All versions](../README.md) · [Research summary](../../README.md) · [Results](../../results/archive/arith-route-v1/summary.csv)

Use 96 arithmetic calibration expressions to rank heads and fit signed pooling weights on frozen J++ features.

## Source map

| File | Purpose or main definitions |
|---|---|
| [main.py](main.py) | OLMo arithmetic. Only the calibration stage sees labels before selection. |
| [contrast.json](contrast.json) | Saved configuration or benchmark inputs |
| [design.py](design.py) | One immutable calibration set and two test sets. |
| [fit.json](fit.json) | Saved configuration or benchmark inputs |
| [official.json](official.json) | Saved configuration or benchmark inputs |
| [report.py](report.py) | Aggregate all locked methods, including the two-direction counterfactual check. |

See the [archive conventions](../README.md#how-to-read-the-code) for dependencies, cached inputs and source signatures.

Shared modules include [lens_evals](../../third_party/jpp_lens/src/lens_evals/).
