# kv-suffix-v1

[All versions](../README.md) · [Research summary](../../README.md) · [Results](../../results/archive/kv-suffix-v1/summary.csv)

Extend edits from each recovered earlier site to later positions within the layer.

## Source map

| File | Purpose or main definitions |
|---|---|
| [plans.py](plans.py) | Intervene at all positions from the first identified token at each layer, inclusively. |
| [combine.py](combine.py) | Cross-check the repeated strength-3 baseline and build a paired combined sweep. |
| [evaluate.py](evaluate.py) | Full suffix grid and exact strength-3 replays using one shared Qwen allocation. |
| [summarize.py](summarize.py) | Aggregate paired swap ranks and requested/realized edit norms on the frozen cohort. |

See the [archive conventions](../README.md#how-to-read-the-code) for dependencies, cached inputs and source signatures.
