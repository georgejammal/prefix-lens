# prompt-selected-readout

[All versions](../README.md) · [Research summary](../../README.md) · [Results](../../results/archive/Prompt-selected-Qwen/scores.csv)

Learn which positions to pool into a single answer list using calibration prompts and transfer controls.

## Source map

| File | Purpose or main definitions |
|---|---|
| [predict.py](predict.py) | Freeze prompt-only choices, then decode exactly one list per item and method. |
| [calibrate.py](calibrate.py) | Measure the single-list top-10 reward on the 80 original fitting prompts. |
| [capture.py](capture.py) | Collect the 60 prospectively written prompt prefixes without any target labels. |
| [evaluate.py](evaluate.py) | Score the saved top-20 lists without refitting or modifying any choices. |
| [fresh_items.py](fresh_items.py) | Prospective small benchmark. Text and gold are exported separately. |
| [select_positions.py](select_positions.py) | Choose a single recipe for each visible prompt before scoring any test labels. |

See the [archive conventions](../README.md#how-to-read-the-code) for dependencies, cached inputs and source signatures.

Shared modules include [workspace_lens](../../third_party/jpp_lens/src/workspace_lens/), [lens_evals](../../third_party/jpp_lens/src/lens_evals/).
