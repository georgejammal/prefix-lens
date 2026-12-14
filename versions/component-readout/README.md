# component-readout

[All versions](../README.md) · [Research summary](../../README.md) · [Results](../../results/archive/Component-readouts/summary.json)

Separate residual, token mixer, MLP and combined outputs before transport. The component runs use their own baselines.

## Source map

| File | Purpose or main definitions |
|---|---|
| [component_score.py](component_score.py) | Score component readouts with the same vocabulary, target variants and 63 opportunities as J++. |
| [component_collect.py](component_collect.py) | Capture the token-mixer and MLP writes at the published benchmark readout position. |
| [headroom.py](headroom.py) | `weights` |
| [quotas.py](quotas.py) | `weights`, `report` |

See the [archive conventions](../README.md#how-to-read-the-code) for dependencies, cached inputs and source signatures.

Shared modules include [hlens](../h-lens/src/hlens/), [workspace_lens](../../third_party/jpp_lens/src/workspace_lens/), [lens_evals](../../third_party/jpp_lens/src/lens_evals/).
