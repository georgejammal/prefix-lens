# vanilla-audit

[All versions](../README.md) · [Research summary](../../README.md) · [Results](../../results/archive/vanilla-audit/metrics.csv)

Check the public J++ evaluator against saved predictions, denominators, readout positions and tie policy.

## Source map

| File | Purpose or main definitions |
|---|---|
| [check.py](check.py) | Recompute the released split and compare saved Qwen baseline predictions. No model inference. |

See the [archive conventions](../README.md#how-to-read-the-code) for dependencies, cached inputs and source signatures.

Shared modules include [workspace_lens](../../third_party/jpp_lens/src/workspace_lens/), [lens_evals](../../third_party/jpp_lens/src/lens_evals/).
