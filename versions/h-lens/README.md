# h-lens

[All versions](../README.md) · [Research summary](../../README.md) · [Results](../../results/archive/results/main-readouts.csv)

Fit the initial J++ reproduction and compare linear, tuned and quadratic readouts. The local hlens package contains the derivative operators and precision guards.

## Source map

| File | Purpose or main definitions |
|---|---|
| [scripts/h_fit.py](scripts/h_fit.py) | Benchmark and fit upstream expert Jacobians with resumable per-model checkpoints. |
| [scripts/h_aux_v.py](scripts/h_aux_v.py) | Exercise the upstream tiny fixtures, precision limit, attention detach, and row cost. |
| [scripts/h_backend_guard.py](scripts/h_backend_guard.py) | Verify the optional FP32-only accelerator against the pinned L40S JVP and Hessian. |
| [scripts/h_background.py](scripts/h_background.py) | Secondary background-logit correction to J++, with fit-only selection. |
| [scripts/h_base_followup.py](scripts/h_base_followup.py) | Complete the Base comparison, shared controls and gate-approved grid in one allocation. |
| [scripts/h_bootstrap.py](scripts/h_bootstrap.py) | Paired, task-stratified item bootstrap with upstream-compatible recall weightings. |
| [scripts/h_calibrate.py](scripts/h_calibrate.py) | Fit a projected Taylor correction using only the first 64 WikiText prompts. |
| [scripts/h_confirm.py](scripts/h_confirm.py) | Lock the primary comparison from fit data and measured cost, then open held-out ranks once. |
| [scripts/h_data.py](scripts/h_data.py) | Materialize the released benchmark and the exact ordered upstream fit prompt pool. |
| [scripts/h_expert_reference.py](scripts/h_expert_reference.py) | Record all eight original BF16-benchmark expert recalls, including unobserved pilot clusters. |
| [scripts/h_experts.py](scripts/h_experts.py) | Compare calibration curvature and Taylor remainder to fitted expert quality. |
| [scripts/h_family.py](scripts/h_family.py) | Verify shared J++ baseline ranks and report the multiplicity-aware confirmatory comparisons. |
| [scripts/h_fill64.py](scripts/h_fill64.py) | Resume an independent segment of the 64-position calibration response. |
| [scripts/h_fixed_paper.py](scripts/h_fixed_paper.py) | Score fixed nonzero H on the paper's published item split with an independently fitted J++. |
| [scripts/h_full.py](scripts/h_full.py) | Precompute the unprojected directional curvature of each item's displacement. |
| [scripts/h_gated_grid.py](scripts/h_gated_grid.py) | Expand the exploratory grid only after a prespecified dense-model pilot passes. |
| [scripts/h_intervention.py](scripts/h_intervention.py) | Rank intermediates under the same-position intervention, with positive retain sign. |
| [scripts/h_kappa.py](scripts/h_kappa.py) | Validate a Hutchinson estimator of vector-valued Hessian Frobenius energy. |
| [scripts/h_mediation.py](scripts/h_mediation.py) | Held-out-document prediction of local sensitivities from residual displacements. |
| [scripts/h_n64.py](scripts/h_n64.py) | Compare fixed readouts on nested 16-, 64- and 256-position curvature estimates. |
| [scripts/h_noise_from_bank.py](scripts/h_noise_from_bank.py) | Reuse full-cohort contractions for independent-position and empirical-bootstrap noise estimates. |
| [scripts/h_norms.py](scripts/h_norms.py) | Measure displacement and quadratic-term concentration on the WikiText pilot positions. |
| [scripts/h_numeric_readout.py](scripts/h_numeric_readout.py) | Check the baseline precision bridge and measure second-order time by sequence length. |
| [scripts/h_olmo_stages.py](scripts/h_olmo_stages.py) | Shared configuration or top-level script |
| [scripts/h_paper_model.py](scripts/h_paper_model.py) | Exact released-paper-checkpoint comparison using its shipped grades and seed-0 split. |
| [scripts/h_paper_recheck.py](scripts/h_paper_recheck.py) | Independent stock single-accelerator score and finalization of the original measured run. |
| [scripts/h_pilot.py](scripts/h_pilot.py) | Pilot the Taylor prediction and its corpus-averaged approximation on unseen WikiText positions. |
| [scripts/h_pilot_batch.py](scripts/h_pilot_batch.py) | Run the budgeted pilot measurements with persistent per-experiment results. |
| [scripts/h_pipeline.py](scripts/h_pipeline.py) | Run short, checkpointed preparation stages in a single Slurm allocation. |
| [scripts/h_prepare.py](scripts/h_prepare.py) | Grade, split, and prepare the matching affine baseline or upstream J++ router. |
| [scripts/h_published_split.py](scripts/h_published_split.py) | Reconstruct the paper-checkpoint split using its official tokenizer and released grades. |
| [scripts/h_released.py](scripts/h_released.py) | Check the independent released OLMo lens using the same grades, split and readout code. |
| [scripts/h_repro_eval.py](scripts/h_repro_eval.py) | Fit the matched plain-gradient arm and Tuned Lens, then evaluate the full R grid. |
| [scripts/h_response.py](scripts/h_response.py) | Pre-lock a nonzero diagnostic and measure the response to the curvature coefficient. |
| [scripts/h_router_quadratic.py](scripts/h_router_quadratic.py) | Learn the residual dependence of upstream expert Jacobians from unlabelled WikiText. |
| [scripts/h_router_seed.py](scripts/h_router_seed.py) | Replicate the upstream 64-prompt IT fit with a second independently fitted router. |
| [scripts/h_score.py](scripts/h_score.py) | Fit-only selection followed by a locked, paired held-out readout evaluation. |
| [scripts/h_short_score.py](scripts/h_short_score.py) | Run the already locked, low-memory held-out scoring stages within one allocated GPU. |
| [scripts/h_signed_shrink.py](scripts/h_signed_shrink.py) | Test signed curvature shrinkage and a larger published expert-count control. |
| [scripts/h_snr.py](scripts/h_snr.py) | Estimate uncertainty of the calibrated vector from the independent calibration contributions. |
| [scripts/h_snr_breadth.py](scripts/h_snr_breadth.py) | Five disjoint calibration draws on 200 held-out displacements at N=16 and 32. |
| [scripts/h_snr_long.py](scripts/h_snr_long.py) | Estimate calibration noise from five disjoint, 64-position draws without test labels. |
| [scripts/h_symmetry.py](scripts/h_symmetry.py) | Measure bilinear symmetry on 200 independent direction pairs per source block. |
| [scripts/h_validate_model.py](scripts/h_validate_model.py) | Precision, replay, AD semantics, target sums and cost on a trained checkpoint. |
| [scripts/h_verify.py](scripts/h_verify.py) | Check the replayed transport, higher derivatives and stop-gradient semantics. |
| [scripts/h_wide_fit.py](scripts/h_wide_fit.py) | Refit a published larger-expert J++ comparator on the exact primary task and text inputs. |
| [src/hlens/attn_detach.py](src/hlens/attn_detach.py) | Qwen3 eager-attention probability detach for the explicit attention ablation. |
| [src/hlens/audits.py](src/hlens/audits.py) | Paired multihop answer/bridge audit and top-token case studies on locked outputs. |
| [src/hlens/cache.py](src/hlens/cache.py) | Share a complete upstream residual cache between concurrent Slurm readers. |
| [src/hlens/device.py](src/hlens/device.py) | Explicit host-staged transfers for PCIe GPU pairs without a reliable peer path. |
| [src/hlens/graph.py](src/hlens/graph.py) | Directional transport derivatives for one replaced block-output activation. |
| [src/hlens/hybrid.py](src/hlens/hybrid.py) | One-scalar hybrid of J++ and a norm-matched affine or identity direction. |
| [src/hlens/readouts.py](src/hlens/readouts.py) | Second-order transports over a calibrated subspace of residual directions. |
| [src/hlens/tuned.py](src/hlens/tuned.py) | A data-matched, per-layer affine Tuned Lens with a frozen teacher and decoder. |

See the [archive conventions](../README.md#how-to-read-the-code) for dependencies, cached inputs and source signatures.

Shared modules include [hlens](../h-lens/src/hlens/), [workspace_lens](../../third_party/jpp_lens/src/workspace_lens/), [lens_evals](../../third_party/jpp_lens/src/lens_evals/).
