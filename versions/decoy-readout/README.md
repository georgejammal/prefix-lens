# decoy-readout

[All versions](../README.md) · [Research summary](../../README.md) · [Results](../../results/archive/decoy-frozen/report.json)

Compare separate searches for the target and foil with evaluation of both in the same frozen winning vector.

## Source map

| File | Purpose or main definitions |
|---|---|
| [frozen.py](frozen.py) | Choose a readout with the true concept alone, then rank both concepts on it. |
| [cases.py](cases.py) | Shared configuration or top-level script |
| [frozen_report.py](frozen_report.py) | `main` |
| [report.py](report.py) | Summarize released prompts, reciprocal switches, and illustration pairs separately. |
| [run.py](run.py) | `score`, `main` |

See the [archive conventions](../README.md#how-to-read-the-code) for dependencies, cached inputs and source signatures.

Shared modules include [lens_evals](../../third_party/jpp_lens/src/lens_evals/).
