# kv_pairs

[All versions](../README.md) · [Research summary](../../README.md) · [Results](../../results/recall.csv)

Use one earlier token’s attention write and one current state per draw. This is the implementation exported by the repository root.

## Source map

| File | Purpose or main definitions |
|---|---|
| [reader.py](reader.py) | Prefix Lens for a single, unpadded cached decoding step on Qwen or OLMo. |

The public API is re-exported from [prefix_lens.py](../../prefix_lens.py). Use the [root evaluator](../../evaluate.py) and [frozen inputs](../../benchmark/) for the paper comparison. The [ranks](../../results/ranks.csv) give the best rank at each of five nested budgets.
