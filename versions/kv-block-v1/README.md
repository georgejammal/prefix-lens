# kv-block-v1

[All versions](../README.md) · [Research summary](../../README.md) · [Results](../../results/archive/kv-block-v1/recall10.csv)

Test isolated writes against residual and MLP alternatives for the same 1,000 pairs.

## Source map

| File | Purpose or main definitions |
|---|---|
| [core.py](core.py) | One frozen pair order, three alternatives for the second vector only. |
| [diagnostics.py](diagnostics.py) | Inspect lag sensitivity from the saved lists. No new projections or searches. |
| [evaluate.py](evaluate.py) | Matched 1,000-pair J++ comparison. No training or target-directed sampling. |
| [report.py](report.py) | Paired Recall@10, with prompts resampled within tasks and all methods kept together. |

See the [archive conventions](../README.md#how-to-read-the-code) for dependencies, cached inputs and source signatures.
