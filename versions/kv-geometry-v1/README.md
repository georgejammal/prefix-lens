# kv-geometry-v1

[All versions](../README.md) · [Research summary](../../README.md) · [Results](../../results/archive/kv-geometry-v1/macro.csv)

Vary position and layer geometry, repeat seeds, and measure overlap across candidate sets.

## Source map

| File | Purpose or main definitions |
|---|---|
| [geometry.py](geometry.py) | Target-free readout coordinates. A lag of zero denotes the current token. |
| [engine.py](engine.py) | Decode a fixed bank of KV pairs. Only the final scoring pass accesses target IDs. |
| [figure.py](figure.py) | Publication figures from the paired main benchmark, with no swap measurements. |
| [overlap.py](overlap.py) | Check exact accepted token IDs throughout each visible prompt. |
| [repeat.py](repeat.py) | Confirm selected methods on new random orders with the same paired prompts. |
| [report.py](report.py) | Verify the saved readouts and compute the five-task macro Recall@10 and paired CIs. |
| [report_repeat.py](report_repeat.py) | Treat random draws as repetitions on each prompt, never as extra prompts. |
| [shortlist.json](shortlist.json) | Saved configuration or benchmark inputs |
| [summary.py](summary.py) | Make a human-readable companion and a compact archive of derived data. |

See the [archive conventions](../README.md#how-to-read-the-code) for dependencies, cached inputs and source signatures.
