# live-kv-v1

[All versions](../README.md) · [Research summary](../../README.md) · [Results](../../results/archive/live-kv-v1/live-comparison.csv)

Extract the current query, cached keys and values, then compare live execution, offline scores, interventions and suppression.

## Source map

| File | Purpose or main definitions |
|---|---|
| [reader.py](reader.py) | Live current-query / cached-KV readout. No prior residuals or labels are used. |
| [controls.py](controls.py) | Paired summaries for the swap controls and the suppression trajectories. |
| [experiment.py](experiment.py) | Paired, cached generation and end-to-end readout timing on the same devices. |
| [fixedkv7.py](fixedkv7.py) | Replay the released J++ swap at seven frozen full-attention layers on Qwen. |
| [fixedkv7_report.py](fixedkv7_report.py) | Pair the fixed seven-depth Qwen swaps to the same prompts and strengths. |
| [groupmax7.py](groupmax7.py) | Qwen J++ swap at one maximum-source-logit layer per nine-block group. |
| [groupmax7_report.py](groupmax7_report.py) | Check selection by traversing readouts in descending logit order, then pair all trials. |
| [interventions.py](interventions.py) | Published swap coordinates, plus explicit changes in selected layers and positions. |
| [maxlogit7.py](maxlogit7.py) | Qwen J++ swap at the seven distinct layers with highest peak source logit. |
| [maxlogit7_report.py](maxlogit7_report.py) | Check selection by traversing readouts in descending logit order, then pair all trials. |
| [report.py](report.py) | Validate and summarize complete paired experiments. No inference is performed here. |
| [selector_report.py](selector_report.py) | Validate layer choices independently of the GPU worker. Report matched results. |
| [selector_swap.py](selector_swap.py) | Compare top-10 layer votes with maximum source logits on Qwen swap prompts. |
| [stock.py](stock.py) | Replay each swap separately with the upstream J++ runner and saved winning layers. |
| [stock_report.py](stock_report.py) | Verify every comparison shares the same prompts and summarize upstream runs. |
| [suppression.py](suppression.py) | Score only the copied sentence, before and after ablation. |
| [type_report.py](type_report.py) | Validate and summarize matched swaps using independent saved selectors and clean ranks. |
| [type_swap.py](type_swap.py) | Qwen swap at seven layers. Match fixed depths and restrict frozen votes by block type. |
| [winning_pairs.py](winning_pairs.py) | Reconstruct every tied Qwen candidate using the exact proposal order. |

See the [archive conventions](../README.md#how-to-read-the-code) for dependencies, cached inputs and source signatures.

Shared modules include [hlens](../h-lens/src/hlens/), [workspace_lens](../../third_party/jpp_lens/src/workspace_lens/), [lens_evals](../../third_party/jpp_lens/src/lens_evals/).
