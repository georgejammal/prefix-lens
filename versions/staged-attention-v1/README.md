# staged-attention-v1

[All versions](../README.md) · [Research summary](../../README.md) · [Results](../../results/archive/staged-attention-v1/macro.csv)

Study attention pooling, score temperature, direction and the relative roles of mixing across time and depth.

## Source map

| File | Purpose or main definitions |
|---|---|
| [pooling.py](pooling.py) | Token- and layer-aware pooling. No target, label, task name or token ID is an input. |
| [capture_fit.py](capture_fit.py) | Collect all prefix layers for the original fit split and verify archived overlaps. |
| [compare.py](compare.py) | Paired held-out effects of pooling and direction at identical output budgets. |
| [consolidate.py](consolidate.py) | Collect the main outcomes and verify the replayed direction independently. |
| [design.py](design.py) | Predeclared exploration with fit-only feedback, independent for each model/lens/depth. |
| [prior_temperature.py](prior_temperature.py) | Re-score the prior fixed seven-query fit predictions for each temperature. |
| [reverse.py](reverse.py) | Exploratory fifth batch. Isolate the earlier anchor, context mean and learned choice of attention rule. |
| [study.py](study.py) | One GPU per model. Finish and score a fitting round before designing its successor. |
| [summarize_attention.py](summarize_attention.py) | Score only after the held-out prediction files are fixed. |

See the [archive conventions](../README.md#how-to-read-the-code) for dependencies, cached inputs and source signatures.

Shared modules include [lens_evals](../../third_party/jpp_lens/src/lens_evals/).
