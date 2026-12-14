# depth

[All versions](../README.md) · [Research summary](../../README.md) · [Results](../../results/archive/J++-depth-interpolation/scores.csv)

Compare seven layers, all layers, interpolated depths and the unembedding baselines on the same prompts.

## Source map

| File | Purpose or main definitions |
|---|---|
| [depth_score.py](depth_score.py) | Score all real and interpolated residuals with the released candidate and tie conventions. |
| [analyze.py](analyze.py) | Summarize clipped top-ten ranks with item pairing and equal task weights. |
| [collect.py](collect.py) | Collect benchmark and calibration residuals from the pinned paper checkpoint. |
| [depth_collect.py](depth_collect.py) | Historical import name for the model and revision in collect.py. |
| [depth_common.py](depth_common.py) | Shared paths and the checkpoint's own vocabulary decoder. |
| [depth_fit.py](depth_fit.py) | Fit missing affine Tuned Lens maps with the original seven-layer recipe. |
| [recall5.py](recall5.py) | `delta` |
| [report.py](report.py) | Write a compact held-out report from the verified scores. |
| [verify.py](verify.py) | Independently recompute all eight headline conditions with the released scorer. |

See the [archive conventions](../README.md#how-to-read-the-code) for dependencies, cached inputs and source signatures.

Shared modules include [hlens](../h-lens/src/hlens/), [workspace_lens](../../third_party/jpp_lens/src/workspace_lens/), [lens_evals](../../third_party/jpp_lens/src/lens_evals/).
