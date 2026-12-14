# multiway-readout

[All versions](../README.md) · [Research summary](../../README.md) · [Results](../../results/archive/Qwen-multiway-readout/union-scores.csv)

Compare sampled pairs, triples and larger recipes with learned single-list pooling and unions. Several budgets are intentionally much larger than those of the KV reader.

## Source map

| File | Purpose or main definitions |
|---|---|
| [prefix_evidence.py](prefix_evidence.py) | Full-prefix J++ evidence using multiple layers and distinct token positions. |
| [add_one.py](add_one.py) | Score 63 real J++ readouts plus one learned list per prompt. |
| [augment.py](augment.py) | Test fit-only concept retrieval and visible-word compatibility as a separate hybrid reader. |
| [capture.py](capture.py) | Collect the 60 prospectively written prompt prefixes without any target labels. |
| [capture_prefix.py](capture_prefix.py) | Capture 16 evenly spaced depths at every token visible to the current readout. |
| [combine.py](combine.py) | Audit a public, fixed collection of lists and the hybrid's marginal contribution. |
| [coverage.py](coverage.py) | Measure the size and prompt specificity of the union of the top-ten lists. |
| [evidence.py](evidence.py) | Collect label-blind vocabulary evidence from frozen single and mixed J++ states. |
| [fit_mixtures.py](fit_mixtures.py) | Learn sparse layer/position mixtures from fit labels. Produce independent single lists. |
| [learn.py](learn.py) | Fit one-list evidence rankers on the official 80-prompt calibration set. |
| [prefix_fit.py](prefix_fit.py) | Evaluate the marginal contribution of every prefix position to a single list. |
| [prefix_report.py](prefix_report.py) | Score the full-prefix readers and reconstruct an exact diagnostic union. |
| [prepare.py](prepare.py) | Transport each residual once, preserving the original single-position controls. |
| [report.py](report.py) | Audit frozen single-list outputs and compute separate multi-readout diagnostics. |
| [sweep_profiles.py](sweep_profiles.py) | Families used for each Qwen J++ best-hit sweep, in archive order. |

See the [archive conventions](../README.md#how-to-read-the-code) for dependencies, cached inputs and source signatures.

Shared modules include [workspace_lens](../../third_party/jpp_lens/src/workspace_lens/), [lens_evals](../../third_party/jpp_lens/src/lens_evals/).
