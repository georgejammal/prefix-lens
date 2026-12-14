# kv-top-sites-v1

[All versions](../README.md) · [Research summary](../../README.md) · [Results](../../results/archive/kv-top-sites-v1/summary.csv)

Rank qualifying earlier inputs and cap the number of distinct sites per prompt. Compare matched random sets.

## Source map

| File | Purpose or main definitions |
|---|---|
| [plans.py](plans.py) | Rank unique earlier sites by the best source rank of any supporting pair. |
| [evaluate.py](evaluate.py) | Joint interventions on all successful Qwen Prefix Lens pairs. |
| [report.py](report.py) | Build an exploratory comparison from complete prompt sets only. |
| [summarize.py](summarize.py) | Aggregate paired swap ranks and requested/realized edit norms on the frozen cohort. |
| [validate.py](validate.py) | Independent cap, replay and eligibility checks using only saved trial ranks. |

See the [archive conventions](../README.md#how-to-read-the-code) for dependencies, cached inputs and source signatures.
