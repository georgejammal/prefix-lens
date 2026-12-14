# qwen-oracle-geometry-v1

[All versions](../README.md) · [Research summary](../../README.md) · [Results](../../results/archive/qwen-oracle-geometry-v1/geometry-selectors.csv)

Measure where hits occur, how they cluster, and which distances might select informative states without a target.

## Source map

| File | Purpose or main definitions |
|---|---|
| [vectors.py](vectors.py) | Summarize Qwen residual and transported cosine geometry without unembedding. |
| [angle_selector.py](angle_selector.py) | Ablate endpoint angle versus an equally sized geometry-only template bank. |
| [cosine_report.py](cosine_report.py) | Matched comparisons within a prompt and target. Give each eligible target equal weight. |
| [positions.py](positions.py) | Within-prompt location rates, ceilings and single-state clustering from exact hits. |
| [selector.py](selector.py) | Replay a coordinate-only selector on per-prompt oracle predictions with five grouped folds. |

See the [archive conventions](../README.md#how-to-read-the-code) for dependencies, cached inputs and source signatures.
