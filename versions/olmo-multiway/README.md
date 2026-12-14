# olmo-multiway

[All versions](../README.md) · [Research summary](../../README.md) · [Results](../../results/archive/OLMo-multiway-readout/scores.csv)

Adapt the nearby-position and full-prefix sweeps to OLMo. Track duplicate candidates and union coverage.

## Source map

| File | Purpose or main definitions |
|---|---|
| [olmo_sweep.py](olmo_sweep.py) | Score the frozen Qwen row 4/5 recipes using OLMo's own states and maps. |
| [olmo_prefix.py](olmo_prefix.py) | Capture OLMo states only through the benchmark's designated readout token. |
| [summarize.py](summarize.py) | Aggregate held-out OLMo target ranks using the benchmark's equal-task weights. |

See the [archive conventions](../README.md#how-to-read-the-code) for dependencies, cached inputs and source signatures.
