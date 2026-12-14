# route-search-v2

[All versions](../README.md) · [Research summary](../../README.md) · [Results](../../results/archive/route-search-v2/selected-results.csv)

Evaluate fixed routes, query-dependent retrieval, learned rankers, feedback, lexical controls and methods that skip repeated output tokens.

## Source map

| File | Purpose or main definitions |
|---|---|
| [routes.py](routes.py) | Use the model's own within-head associations to pool visible prefix states. |
| [adaptive.py](adaptive.py) | Batched upper-confidence-bound search over the visible prefix. |
| [analysis_fit.py](analysis_fit.py) | Check the 100-list coverage selector against all 200 scored candidates, fitting data only. |
| [audit.py](audit.py) | Offline checks for budget, leakage, identical baselines and prompt identity. |
| [blend_job.py](blend_job.py) | Exploratory ablation of word shape and orthographic matching. |
| [centroid.py](centroid.py) | Exploratory context prior with one additional vocabulary projection per method. |
| [cohorts.py](cohorts.py) | Sensitivity to calibration-target reuse and changing model cohorts. |
| [competition.py](competition.py) | Separate conditional and unconditional vocabulary ranking on identical sets of probes. |
| [contrast.py](contrast.py) | Exploratory strict-top-ten contrast over the last available source depths. |
| [controls.py](controls.py) | Compare the same number of distinct predictions and all off-diagonal prompt pairings. |
| [evidence.py](evidence.py) | Tiny shared vocab ranker. No feature encodes item, task, answer string or token ID. |
| [experiment.py](experiment.py) | Small-batch fitting screen. Each configuration has its own 200-candidate allowance. |
| [feedback.py](feedback.py) | Greedy hidden-space feedback using already-read tokens. |
| [filters.py](filters.py) | Small signed depth filters, with a shared data-dependent gate on the time axis. |
| [finalist.py](finalist.py) | Select algorithms on each model's own fitting split. Freeze before held-out scoring. |
| [fusion_job.py](fusion_job.py) | Isolate what time and depth add to the learned ranker, holding all learned |
| [heldout.py](heldout.py) | Lock policies, generate predictions, and do not score any held-out target here. |
| [hybrid.py](hybrid.py) | Refine the semantic signal using fit-only feedback. |
| [innovation.py](innovation.py) | Pure hidden-space ablation. No words or scored predictions feed back into vectors. |
| [jpp_eval.py](jpp_eval.py) | Native J++ decoding and scoring for the new Qwen readouts. |
| [learn.py](learn.py) | Train only on the original calibration prompts, using four folds for model selection. |
| [lexical.py](lexical.py) | Optional lexical-affinity controls using the model's frozen input and output weights. |
| [local_test.py](local_test.py) | No GPUs, network access or archived prompt states needed for these tests. |
| [mass_job.py](mass_job.py) | Last calibration screen for word-level retrieval using a soft alias pool. |
| [metrics.py](metrics.py) | Offline evaluation. All input files contain locked predictions. No method selection here. |
| [native.py](native.py) | Replay pinned native attention on saved block inputs without a language-model pass. |
| [novelty.py](novelty.py) | Online deflation and an explicitly separate, diversity-adjusted decoding control. |
| [plots.py](plots.py) | Generate the static scientific figures from the offline evaluation tables. |
| [prefix_reader.py](prefix_reader.py) | Standalone target-blind Prefix Lens. Only NumPy and PyTorch are required. |
| [proposals.py](proposals.py) | Target-independent pools. A candidate counts when its vocabulary is scored. |
| [pursuit.py](pursuit.py) | Online coverage pursuit. The ranker is always the original output head. |
| [pursuit_job.py](pursuit_job.py) | Stage online threshold fits on the fitting cohort. Compare three source banks. |
| [qwen_ablation.py](qwen_ablation.py) | Qwen-only, offline comparison of selectors on identical candidate pools. |
| [rank_job.py](rank_job.py) | Fit one small linear model per decoder on its original calibration prompts. |
| [ranked_reader.py](ranked_reader.py) | Portable inference for the learned ranker. Only local dependencies are |
| [refinement.py](refinement.py) | Refine the fitting winner's recency and single-state allocation, keeping one family. |
| [replay_scores.py](replay_scores.py) | Verify the compact kit offline. Run 'python replay_scores.py' in the extracted directory. |
| [report.py](report.py) | Build the research note entirely from saved results. |
| [semantic.py](semantic.py) | Study a normalized output head and a second, semantic retrieval step. |
| [simple_job.py](simple_job.py) | Calibrate strength on one joint schedule. Carry it to all matched controls. |
| [source_data.py](source_data.py) | Read only the prescribed visible prefix. Keep scoring labels out of the readout. |
| [specificity.py](specificity.py) | Strict exposure controls and same-task distractors, evaluated only after prediction. |
| [stratified.py](stratified.py) | Fitting-only ablations for a stratified time x depth search. |
| [surface.py](surface.py) | Exploratory surface-form diversity. It changes the later ranking rule, not the grader. |
| [tangent.py](tangent.py) | Two-pass hidden-space search. Every returned list is a true masked top 10. |
| [task_gains.py](task_gains.py) | Prompt-paired intervals for the two different seven-state controls. |
| [train_context.py](train_context.py) | Frozen signed filters with a single shared lexical cue. No J++ weights loaded. |
| [tree_job.py](tree_job.py) | Cross-fit feature trees with prompt folds on calibration data, then freeze before test. |
| [tree_rank.py](tree_rank.py) | Small gradient-boosted decision trees to rank the cached, target-free readouts. |
| [validate.py](validate.py) | Cross-check split, candidate limits, independently replayed ranks and reference hits. |
| [verify_and_check.py](verify_and_check.py) | Recovery path for slow storage. Share the same decoder between two checks. |
| [verify_reader.py](verify_reader.py) | Independent replay of the portable reader against archived per-prompt predictions. |
| [wide.py](wide.py) | Freeze a shared bank with 200 projections. Preserve shortlist evidence for tree ranking. |
| [word_mass.py](word_mass.py) | Pool evidence across capitalization and leading-space variants, without |

See the [archive conventions](../README.md#how-to-read-the-code) for dependencies, cached inputs and source signatures.
