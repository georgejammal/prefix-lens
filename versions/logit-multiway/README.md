# logit-multiway

[All versions](../README.md) · [Research summary](../../README.md) · [Results](../../results/archive/Logit-multiway-readout/scores.csv)

Repeat the recipe search in raw hidden space. Audit accepted targets that already occur in the prefix.

## Source map

| File | Purpose or main definitions |
|---|---|
| [run.py](run.py) | Replay the fixed row 4 and 5 searches directly on cached raw residual states. |
| [audit_visible_targets.py](audit_visible_targets.py) | Export the token-level copying audit from the two frozen TAU run archives. |
| [report.py](report.py) | Audit exact search budgets and compare Logit Lens/J++ on identical targets. |
| [score_visible_targets.py](score_visible_targets.py) | Rescore rows 4 and 5 after removing prompts with a literal target exposure. |

See the [archive conventions](../README.md#how-to-read-the-code) for dependencies, cached inputs and source signatures.

Shared modules include [lens_evals](../../third_party/jpp_lens/src/lens_evals/).
