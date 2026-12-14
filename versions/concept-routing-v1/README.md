# concept-routing-v1

[All versions](../README.md) · [Research summary](../../README.md) · [Results](../../results/archive/concept-routing-v1/recall10.csv)

Compare fixed heads with activation-conditioned routing. Replay the same selected heads with and without a marginal MLP response.

## Source map

| File | Purpose or main definitions |
|---|---|
| [representation.py](representation.py) | Extract earlier-token head contributions and their marginal MLP responses at the designated query. |
| [audit_choices.py](audit_choices.py) | Reproduce selection from archived fit statistics and cluster IDs with no prompt or target access. |
| [evalolmo.py](evalolmo.py) | Shared configuration or top-level script |
| [evalqwen.py](evalqwen.py) | Shared configuration or top-level script |
| [fit_audit.py](fit_audit.py) | Descriptive fit-only measurements. No evaluation targets or scoring. |
| [mlp_ablation.py](mlp_ablation.py) | Paired removal of the marginal MLP write from an already fitted 64-head lens. |
| [mlp_report.py](mlp_report.py) | Analyze paired marginal MLP removal without fitting or selecting any new heads. |
| [qwen_bank.py](qwen_bank.py) | Qwen3.6-27B. Capture 15 eligible full-attention blocks and calibrate their activation clusters. |
| [replay_reference.py](replay_reference.py) | Compare released-seed J++ and the first 32/63/64 Prefix Lens pairs before evaluating the new selector. |
| [report.py](report.py) | Recompute macro Recall@10, paired differences and diagnostics on the original held-out prompts. |
| [select_heads.py](select_heads.py) | Fit on intermediate-concept ranks. The inference API receives only activations. |
| [train.py](train.py) | Collect fitting ranks across the entire 31 x 32 candidate bank on the development split only. |
| [verify_run.py](verify_run.py) | Freeze head selection, then evaluate on held-out prompts. Score a shared vector only once. |
| [wiki.py](wiki.py) | Recompute 8 WikiText clusters per eligible OLMo block with the J++ procedure. |

See the [archive conventions](../README.md#how-to-read-the-code) for dependencies, cached inputs and source signatures.

Shared modules include [hlens](../h-lens/src/hlens/), [workspace_lens](../../third_party/jpp_lens/src/workspace_lens/), [lens_evals](../../third_party/jpp_lens/src/lens_evals/).
