# qwen-prefix-oracle-v1

[All versions](../README.md) · [Research summary](../../README.md) · [Results](../../results/archive/qwen-prefix-oracle-v1/exact-recall10.csv)

Score the entire fixed candidate pool offline to establish the best possible union for that pool. The oracle sees the labels.

## Source map

| File | Purpose or main definitions |
|---|---|
| [oracle.py](oracle.py) | Exhaustively grade the frozen full-prefix bank. Selectors never consume this file. |
| [report.py](report.py) | Summarize exhaustive per-candidate hits and verify an attainable 100-list oracle. |

See the [archive conventions](../README.md#how-to-read-the-code) for dependencies, cached inputs and source signatures.
