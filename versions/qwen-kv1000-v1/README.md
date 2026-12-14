# qwen-kv1000-v1

[All versions](../README.md) · [Research summary](../../README.md) · [Results](../../results/archive/qwen-kv1000-v1/recall10.csv)

Extend the Qwen KV sweep to larger budgets and preserve the nested order.

## Source map

| File | Purpose or main definitions |
|---|---|
| [extend.py](extend.py) | Extend the frozen uniform KV sequence to 1,000. Only decode the 800 new rows. |
| [report.py](report.py) | Reproduce the official macro Recall@10 at all requested prefix lengths. |

See the [archive conventions](../README.md#how-to-read-the-code) for dependencies, cached inputs and source signatures.
