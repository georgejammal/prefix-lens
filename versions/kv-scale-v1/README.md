# kv-scale-v1

[All versions](../README.md) · [Research summary](../../README.md) · [Results](../../results/archive/kv-scale-v1/confirm-scores.csv)

Change residual and attention intervention strengths independently. Separate screening and confirmation results.

## Source map

| File | Purpose or main definitions |
|---|---|
| [methods.py](methods.py) | A fixed Qwen intervention grid. Independent strengths for residual and attention edits. |
| [check.py](check.py) | Replay the published eligibility and success table from the raw per-prompt ranks. |
| [combined.py](combined.py) | One table of serial experiments and their per-prompt differences. |
| [extra.py](extra.py) | Post-screen check of the largest gains over the weaker single-layer controls. |
| [summarize.py](summarize.py) | Recompute aggregate, matched and out-of-category metrics from raw worker outputs. |
| [sweep.py](sweep.py) | Magnitude and specificity of Qwen swaps using frozen KV-pair selections. |

See the [archive conventions](../README.md#how-to-read-the-code) for dependencies, cached inputs and source signatures.

Shared modules include [lens_evals](../../third_party/jpp_lens/src/lens_evals/).
