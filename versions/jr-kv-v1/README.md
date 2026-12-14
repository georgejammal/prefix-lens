# jr-kv-v1

[All versions](../README.md) · [Research summary](../../README.md) · [Results](../../results/archive/figure1-all-v1/recall10.csv)

Fit and score Jacobian and relevance-based baseline lenses used in the reproduction.

## Source map

| File | Purpose or main definitions |
|---|---|
| [fit.py](fit.py) | Fit pooled Jacobians using the released trainer, with resumable prompt shards. |
| [common.py](common.py) | Shared, pinned data and model settings for J-Lens and R-Lens. |
| [score.py](score.py) | Merge a complete fit and compare seven current states to 1,000 pure KV pairs. |
| [score_olmo.py](score_olmo.py) | Score both completed OLMo fits on identical live captures, including block 0. |
| [score_olmo_v1.py](score_olmo_v1.py) | Score both completed OLMo fits on identical live captures, including block 0. |
| [sharded.py](sharded.py) | Two-GPU Qwen fit. Never send an index tensor over a GPU peer link. |

See the [archive conventions](../README.md#how-to-read-the-code) for dependencies, cached inputs and source signatures.

Shared modules include [hlens](../h-lens/src/hlens/), [workspace_lens](../../third_party/jpp_lens/src/workspace_lens/).
