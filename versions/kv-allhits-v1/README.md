# kv-allhits-v1

[All versions](../README.md) · [Research summary](../../README.md) · [Results](../../results/archive/kv-allhits-v1/summary.csv)

Build edits from all pairs that recover the supplied concept. Compare individual sites with whole-layer edits.

## Source map

| File | Purpose or main definitions |
|---|---|
| [plans.py](plans.py) | Select sites solely from the original-concept ranks of the archived pair bank. |
| [compare.py](compare.py) | Matched-strength comparisons on exactly the same prompt IDs. |
| [evaluate.py](evaluate.py) | Joint interventions on all successful Qwen Prefix Lens pairs. |
| [summarize.py](summarize.py) | Aggregate paired swap ranks and requested/realized edit norms on the frozen cohort. |

See the [archive conventions](../README.md#how-to-read-the-code) for dependencies, cached inputs and source signatures.
