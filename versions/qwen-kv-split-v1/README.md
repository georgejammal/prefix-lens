# qwen-kv-split-v1

[All versions](../README.md) · [Research summary](../../README.md) · [Results](../../results/archive/qwen-kv-split-v1/recall10.csv)

Compare pairs alone with standalone states and mixed allocations at the same total budget.

## Source map

| File | Purpose or main definitions |
|---|---|
| [score.py](score.py) | Score only the extra seven pairs and previously unscored singletons. |
| [report.py](report.py) | Paired coverage on Qwen with the original ordering and alternative list splits. |

See the [archive conventions](../README.md#how-to-read-the-code) for dependencies, cached inputs and source signatures.
