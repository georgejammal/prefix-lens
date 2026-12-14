# kv-baselines-v1

[All versions](../README.md) · [Research summary](../../README.md) · [Results](../../results/archive/kv-baselines-v1/grid.csv)

Compare the alternative lens directions against dense J++ and selected Prefix Lens edits.

## Source map

| File | Purpose or main definitions |
|---|---|
| [evaluate.py](evaluate.py) | Swap the same concepts on the frozen Qwen cohort with seven different readers. |
| [audit.py](audit.py) | Compare the new shared batch with both archived sweeps, prompt by prompt. |
| [summarize.py](summarize.py) | Validate the fixed cohort and tabulate every strength before choosing a per-method maximum. |

See the [archive conventions](../README.md#how-to-read-the-code) for dependencies, cached inputs and source signatures.
