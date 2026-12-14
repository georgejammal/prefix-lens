# qwen-prefix100-v1

[All versions](../README.md) · [Research summary](../../README.md) · [Results](../../results/archive/qwen-prefix100-v1/recall10.csv)

Select at most 100 candidates from a wider hidden-state pool using attention and farthest-first selection.

## Source map

| File | Purpose or main definitions |
|---|---|
| [search.py](search.py) | Target-blind candidate construction and selection. Sites are lag * 63 + layer. |
| [report.py](report.py) | Aggregate official Recall@10 after both shards finish. Safe to invoke from both workers. |
| [worker.py](worker.py) | Run four target-blind selectors on Qwen. Persist selections and Recall@10 evidence. |

See the [archive conventions](../README.md#how-to-read-the-code) for dependencies, cached inputs and source signatures.
