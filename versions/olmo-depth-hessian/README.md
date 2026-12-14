# olmo-depth-hessian

[All versions](../README.md) · [Research summary](../../README.md) · [Results](../../results/archive/OLMo-depth-and-Hessian/hessian/N16/scalar-curves.csv)

Repeat curvature estimation, depth interpolation and tuned decoding on OLMo with model-specific normalization.

## Source map

| File | Purpose or main definitions |
|---|---|
| [od_derivatives.py](od_derivatives.py) | Full-width OLMo suffix derivatives with resumable groups of benchmark items. |
| [od_collect.py](od_collect.py) | Record the same model-specific benchmark cohort and 64+8 WikiText prompts. |
| [od_common.py](od_common.py) | Pinned inputs, storage and cohort handling for the OLMo runs. |
| [od_grid.py](od_grid.py) | Compare equally sized adjacent and shuffled interpolation grids in final-layer space. |
| [od_score.py](od_score.py) | Select OLMo Hessian weights on the fit split and score all five held-out tasks. |
| [od_tuned.py](od_tuned.py) | Fit missing affine Tuned Lens maps with the original seven-layer recipe. |

See the [archive conventions](../README.md#how-to-read-the-code) for dependencies, cached inputs and source signatures.

Shared modules include [workspace_lens](../../third_party/jpp_lens/src/workspace_lens/), [lens_evals](../../third_party/jpp_lens/src/lens_evals/).
