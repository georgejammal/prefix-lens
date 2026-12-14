# hessian-all

[All versions](../README.md) · [Research summary](../../README.md) · [Results](../../results/archive/Hessian-all-layers/per-task-hessian-comparison.csv)

Estimate directional curvature and token cross terms with Hessian vector products. The runner saves derivative batches for reuse across weight choices.

## Source map

| File | Purpose or main definitions |
|---|---|
| [ha_engine.py](ha_engine.py) | Directional first and second derivatives of the actual decoder blocks. |
| [ha_collect.py](ha_collect.py) | Collect centered-direction inputs and pinned calibration sequences for Qwen3.6-27B. |
| [ha_run.py](ha_run.py) | All-layer unprojected Hessian and previous-layer cross-token terms, written atomically. |
| [ha_score.py](ha_score.py) | Fixed scalar curves on 63 layers. Select on 80 fitting items and report 329 held-out items. |
| [ha_smoke.py](ha_smoke.py) | Shared configuration or top-level script |

See the [archive conventions](../README.md#how-to-read-the-code) for dependencies, cached inputs and source signatures.

Shared modules include [hlens](../h-lens/src/hlens/), [workspace_lens](../../third_party/jpp_lens/src/workspace_lens/), [lens_evals](../../third_party/jpp_lens/src/lens_evals/).
