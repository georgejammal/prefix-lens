# targeted-search

[All versions](../README.md) · [Research summary](../../README.md) · [Results](../../results/archive/Targeted-readout-search/scores.csv)

Use a supplied intermediate to guide low-rank search over depth and token position. Each target may follow a different path.

## Source map

| File | Purpose or main definitions |
|---|---|
| [search.py](search.py) | Three nested searches. Source coordinates are (token position, layer). |
| [collect.py](collect.py) | Capture only the visible prefix. Keep the original archived current-token controls. |
| [olmo.json](olmo.json) | Saved configuration or benchmark inputs |
| [qwen.json](qwen.json) | Saved configuration or benchmark inputs |
| [score.py](score.py) | Score both lenses and both depth schedules from one frozen prefix capture. |
| [settings.py](settings.py) | `schedules` |
| [summarize.py](summarize.py) | Verify all prompt files and produce prompt-weighted task and macro reports. |

See the [archive conventions](../README.md#how-to-read-the-code) for dependencies, cached inputs and source signatures.

Shared modules include [workspace_lens](../../third_party/jpp_lens/src/workspace_lens/).
