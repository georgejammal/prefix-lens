# guided-seven

[All versions](../README.md) · [Research summary](../../README.md) · [Results](../../results/archive/guided-seven/target-ranks.csv)

Restore the seven-layer target-guided beam search with early stopping at an exact rank of one. Its frozen vocabulary mask belongs to this version.

## Source map

| File | Purpose or main definitions |
|---|---|
| [search.py](search.py) | Rank annotated intermediate tokens across single states and equal-weight mixtures. |
| [ablations.py](ablations.py) | Summarize exact target ranks from the saved seven-layer candidate searches. |
| [fused_ranks.py](fused_ranks.py) | Exact FP32 vocabulary scan with no materialized mixture-by-vocabulary tensor. |
| [readout.py](readout.py) | Evaluate seven-layer J++ on the saved token prefixes or archived activations. |
| [requirements.txt](requirements.txt) | Environment for this version |
| [vocabulary-mask.json](vocabulary-mask.json) | Saved configuration or benchmark inputs |

See the [archive conventions](../README.md#how-to-read-the-code) for dependencies, cached inputs and source signatures.

Shared modules include [workspace_lens](../../third_party/jpp_lens/src/workspace_lens/).
