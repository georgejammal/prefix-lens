# selected-concept

[All versions](../README.md) · [Research summary](../../README.md) · [Results](../../results/archive/Selected-concept-readout/benchmark-summary.csv)

Train on synthetic prompts with competing latent concepts and measure transfer to the five real tasks.

## Source map

| File | Purpose or main definitions |
|---|---|
| [selected_fit.py](selected_fit.py) | Train two direct full-vocabulary readers and compare them with fixed-layer J++. |
| [make_pairs.py](make_pairs.py) | Construct answer-matched pairs without consulting the J++ evaluation items. |
| [selected_collect.py](selected_collect.py) | Collect one Qwen layer at the pre-answer position of each matched prompt. |

See the [archive conventions](../README.md#how-to-read-the-code) for dependencies, cached inputs and source signatures.

Shared modules include [workspace_lens](../../third_party/jpp_lens/src/workspace_lens/), [lens_evals](../../third_party/jpp_lens/src/lens_evals/).
