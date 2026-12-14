# context-components-v1

[All versions](../README.md) · [Research summary](../../README.md) · [Results](../../results/archive/context-components-v1/olmo-heldout.csv)

Isolate attention heads, route groups, sparse MLP channels and memory features. The intervention scripts test transfer across cities and tasks.

## Source map

| File | Purpose or main definitions |
|---|---|
| [candidates.py](candidates.py) | All choices here depend on activations and fixed weights only. Each key is one proposal per layer. |
| [circuit.py](circuit.py) | Measure information movement in native attention without lens directions. |
| [collect.py](collect.py) | Reproduce the frozen readout task splits. Cache the features once before screening. |
| [common.py](common.py) | Project paths and frozen model identities. Jobs run in the J++ checkout. |
| [cross_summary.py](cross_summary.py) | `main` |
| [crossed.py](crossed.py) | Recombine a place and a relation from two *distinct* activations. No J++ or lens. |
| [crossed_initial.py](crossed_initial.py) | Recombine a place and a relation from two *distinct* activations. No J++ or lens. |
| [crossed_next.py](crossed_next.py) | Recombine a place and a relation from two *distinct* activations. No J++ or lens. |
| [display.py](display.py) | `make` |
| [features.py](features.py) | A single unpadded prefix pass. No vocabulary or target is used for extraction. |
| [followup.py](followup.py) | Complete a second screening round, freeze each two-stream method, then score the test split. |
| [masks.json](masks.json) | Saved configuration or benchmark inputs |
| [olmo.json](olmo.json) | Saved configuration or benchmark inputs |
| [order.py](order.py) | Compare two clause orders. Choose wording solely by the clean inputs before any patch. |
| [order_summary.py](order_summary.py) | Consolidate transfer, composition and clean scores for all tested prompt wordings. |
| [paths.py](paths.py) | Mechanistic case studies. Record native OLMo computations before intervening. |
| [probe_routes.py](probe_routes.py) | Compare diagnostic access to the intermediate with causal effects on the answer. |
| [replay.py](replay.py) | Counterfactual last-token decoding under controlled exchanges of internal tensors. |
| [review.py](review.py) | Keep proposal screening on the grade-filtered 20% split, with separate frozen verification. |
| [routing_stats.py](routing_stats.py) | Aggregate native swaps and counterfactual head tests on OLMo. No fitting. |
| [screen.py](screen.py) | Decode a library once. The budget applies to each standalone method, not their union. |
| [second.py](second.py) | Second wave. The source shortlist is chosen on the fitting split of each model. |
| [selection.py](selection.py) | Split-safe selection. No labels are used during inference or to pick a prompt's vectors. |
| [summary.py](summary.py) | Summarize saved OLMo ranks. This never reselects a method on test prompts. |
| [transfer.py](transfer.py) | Transfer eight heads frozen from Cairo and Moscow to two new prompts per city. |
| [transfer_summary.py](transfer_summary.py) | `main` |

See the [archive conventions](../README.md#how-to-read-the-code) for dependencies, cached inputs and source signatures.

Shared modules include [workspace_lens](../../third_party/jpp_lens/src/workspace_lens/), [lens_evals](../../third_party/jpp_lens/src/lens_evals/).
