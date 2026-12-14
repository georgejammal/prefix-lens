# qwen-readout200-v1

[All versions](../README.md) · [Research summary](../../README.md) · [Results](../../results/archive/qwen-readout200-v1/recall10.csv)

Compare earlier residuals with attention contributions under a 200-list budget. Separate selection work from vocabulary projections.

## Source map

| File | Purpose or main definitions |
|---|---|
| [kv.py](kv.py) | Current token block outputs + native, gated per-source KV writes. No historical residual readouts. |
| [archived_routes.py](archived_routes.py) | Grade the original frozen route banks returning all 200 raw top-ten lists. |
| [geometry.py](geometry.py) | Materialize the 200-list geometry policies and a same-coordinate KV/residual control. |
| [geometry_choices.py](geometry_choices.py) | Extend earlier geometry schedules to 200, keeping each method's previous 100. |
| [report.py](report.py) | Verify all per-prompt projections and returned lists. Report five-task macro and paired results. |
| [residual.py](residual.py) | Replay the four full-prefix policies at 200 and extend the earlier FFS orders. |
| [shared.py](shared.py) | Freeze 200 unique readouts, return their original lists. |

See the [archive conventions](../README.md#how-to-read-the-code) for dependencies, cached inputs and source signatures.
