# per-layer-hessian

[All versions](../README.md) · [Research summary](../../README.md) · [Results](../../results/archive/Per-layer-Hessian/leave-one-out/Qwen3.6-27B-N01/recall.csv)

Select either a shared correction or a different correction at each layer. Exclude every target from the test prompt when fitting a fold.

## Source map

| File | Purpose or main definitions |
|---|---|
| [fit_loo.py](fit_loo.py) | Leave one prompt, with all its intermediate labels, out of every Hessian fit. |
| [fit_layer_weights.py](fit_layer_weights.py) | Fit shared and layer-specific Hessian scalars using saved, clipped vocabulary ranks. |

See the [archive conventions](../README.md#how-to-read-the-code) for dependencies, cached inputs and source signatures.
