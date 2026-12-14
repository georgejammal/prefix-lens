# figure1-all-v1

[All versions](../README.md) · [Research summary](../../README.md) · [Results](../../results/archive/figure1-all-v1/recall10.csv)

Score the five baseline families at seven and all eligible layers with the same frozen cohort per model.

## Source map

| File | Purpose or main definitions |
|---|---|
| [evaluate.py](evaluate.py) | Current-token lens comparisons. Score every layer once, then subset offline. |
| [audit.py](audit.py) | Identify target-level changes from the earlier seven-layer figure. |
| [report.py](report.py) | Validate same-prompt readouts and bootstrap prompts within task. |

See the [archive conventions](../README.md#how-to-read-the-code) for dependencies, cached inputs and source signatures.

Shared modules include [workspace_lens](../../third_party/jpp_lens/src/workspace_lens/).
