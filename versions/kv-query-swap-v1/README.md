# kv-query-swap-v1

[All versions](../README.md) · [Research summary](../../README.md) · [Results](../../results/archive/kv-query-swap-v1/grid.csv)

Apply selected interventions to the query and inspect per-prompt effects.

## Source map

| File | Purpose or main definitions |
|---|---|
| [queries.py](queries.py) | Follow one frozen key position through every causal attention query. |
| [summarize.py](summarize.py) | Compare frozen pairs on exactly the same J++-eligible prompts. |
| [validate_scores.py](validate_scores.py) | Check the exported counts against the released top-1 / top-5 evaluator. |

See the [archive conventions](../README.md#how-to-read-the-code) for dependencies, cached inputs and source signatures.

Shared modules include [lens_evals](../../third_party/jpp_lens/src/lens_evals/).
