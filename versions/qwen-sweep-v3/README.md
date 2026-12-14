# qwen-sweep-v3

[All versions](../README.md) · [Research summary](../../README.md) · [Results](../../results/archive/qwen-sweep-v3/recall.csv)

Enumerate single states and spatial, temporal and joint mixtures. Compare representation diversity and vocabulary coverage at controlled budgets.

## Source map

| File | Purpose or main definitions |
|---|---|
| [design.py](design.py) | Label-blind Qwen readout families. A site ID encodes lag * 63 + layer. |
| [budget_replay/ablation_inference.py](budget_replay/ablation_inference.py) | Matched Qwen depth/time ablations from the frozen per-prompt scores. |
| [budget_replay/coverage.cpp](budget_replay/coverage.cpp) | Native kernel used by the readout |
| [budget_replay/replay.py](budget_replay/replay.py) | Replay Qwen's frozen candidate pools with two distinct inference budgets. |
| [budget_replay/report_budgets.py](budget_replay/report_budgets.py) | Compare macro Recall@10 under hard per-prompt caps on projections and lists. |
| [jpp_eval.py](jpp_eval.py) | Native J++ decoding and scoring for the new Qwen readouts. |
| [qwen.json](qwen.json) | Saved configuration or benchmark inputs |
| [report.py](report.py) | Summarize completed checkpoints without reloading any model weights. |
| [run.py](run.py) | Two restartable shards. Decode each distinct recipe exactly once per prompt. |
| [vocabulary-mask.json](vocabulary-mask.json) | Saved configuration or benchmark inputs |

See the [archive conventions](../README.md#how-to-read-the-code) for dependencies, cached inputs and source signatures.

Shared modules include [workspace_lens](../../third_party/jpp_lens/src/workspace_lens/).
