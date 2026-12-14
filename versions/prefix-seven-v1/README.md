# prefix-seven-v1

[All versions](../README.md) · [Research summary](../../README.md) · [Results](../../results/archive/prefix-seven-v1/recall10.csv)

Restrict both sources to seven full-attention layers. Deduplicate draws when a short prompt exhausts the pool.

## Source map

| File | Purpose or main definitions |
|---|---|
| [plan.py](plan.py) | Fixed full-attention blocks. Sample both layers and a strictly earlier token. |
| [evaluate.py](evaluate.py) | Frozen Prefix Lens, 1,000 pairs restricted to seven full-attention blocks. |
| [report.py](report.py) | Compare the seven-block draw with the frozen all-layer order on identical prompts. |

See the [archive conventions](../README.md#how-to-read-the-code) for dependencies, cached inputs and source signatures.
