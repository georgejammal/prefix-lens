# Implementation guide

[Research summary](../README.md) · [Score archive](../results/archive/) · [Maintained evaluator](../evaluate.py)

Each row links to a version, a starting point in the code and the associated evidence. The sections follow the research questions. The names preserve the original experiment identifiers so the results and scripts can be matched. Some versions are controls, benchmark audits or timings.

## How to read the code

- **Live inference** uses [kv_pairs/reader.py](kv_pairs/reader.py). The top-level [API](../prefix_lens.py) imports this module only. The production path never imports legacy research scripts.
- **Target-guided search** in [guided-seven](guided-seven/) takes an explicit concept. [Target-blind KV sampling](kv_pairs/) and the [64-head comparison](tri-lens-v1/) choose vectors without consulting the test concept.
- **Historical code** is grouped by study. Each directory lists its files and where possible the principal functions. A file listed first need not be a runnable CLI. Some modules collect features or write output at import time. Inspect them before executing them.
- **Shared dependencies** include the [pinned J++ source](../third_party/jpp_lens/), its [CLI helpers](../third_party/jpp_lens/scripts/), and [hlens](h-lens/src/hlens/). Many studies use sibling modules with the same name, such as `common`, `reader` and `core`. Use a fresh Python process per study and put the current version first on the module path. Avoid adding every folder to one path.
- **Storage** varies by generation of code. Legacy scripts may expect a research checkout with `work`, `outputs`, `results`, `artifacts`, local model snapshots, or a scratch cache. These are script-specific inputs. The repository ships search plans and compact results where available. It omits raw activations, trained binary weights, cache shards, environments, scheduler wrappers and job logs.
- **Provenance** is historical. Source signatures embedded in plans and scores describe the original runs. Packaging, comments, portable paths, and extracting reader classes into modules change source hashes. Regenerate dependent manifests in an isolated workspace for a new run. Do not override provenance checks or mix old data and new fits.

## Reproduction, depth and curvature

| Version | Code | What it tests | Results |
|---|---|---|---|
| [h-lens](h-lens/) | [scripts/h_fit.py](h-lens/scripts/h_fit.py) | Fit the initial J++ reproduction and compare linear, tuned and quadratic readouts. The local hlens package contains the derivative operators and precision guards. | [CSV](../results/archive/results/main-readouts.csv) |
| [hessian-all](hessian-all/) | [ha_engine.py](hessian-all/ha_engine.py) | Estimate directional curvature and token cross terms with Hessian vector products. The runner saves derivative batches for reuse across weight choices. | [CSV](../results/archive/Hessian-all-layers/per-task-hessian-comparison.csv) |
| [olmo-depth-hessian](olmo-depth-hessian/) | [od_derivatives.py](olmo-depth-hessian/od_derivatives.py) | Repeat curvature estimation, depth interpolation and tuned decoding on OLMo with model-specific normalization. | [CSV](../results/archive/OLMo-depth-and-Hessian/hessian/N16/scalar-curves.csv) |
| [per-layer-hessian](per-layer-hessian/) | [fit_loo.py](per-layer-hessian/fit_loo.py) | Select either a shared correction or a different correction at each layer. Exclude every target from the test prompt when fitting a fold. | [CSV](../results/archive/Per-layer-Hessian/leave-one-out/Qwen3.6-27B-N01/recall.csv) |
| [depth](depth/) | [depth_score.py](depth/depth_score.py) | Compare seven layers, all layers, interpolated depths and the unembedding baselines on the same prompts. | [CSV](../results/archive/J++-depth-interpolation/scores.csv) |
| [nonadjacent-dense](nonadjacent-dense/) | [all_pairs.py](nonadjacent-dense/all_pairs.py) | Scan fixed layer gaps and then every nonadjacent pair. Keep cutoffs and numbers of points per pair separate. | [CSV](../results/archive/All-nonadjacent-J++/scores.csv) |
| [component-readout](component-readout/) | [component_score.py](component-readout/component_score.py) | Separate residual, token mixer, MLP and combined outputs before transport. The component runs use their own baselines. | [JSON](../results/archive/Component-readouts/summary.json) |
| [meeting](meeting/) | [meeting_math.py](meeting/meeting_math.py) | Compare a head, its downstream neuron and the combined signal under the original single-score rule. | [CSV](../results/archive/Single-score-lens/meeting-pairs-qwen-v1/factorial.csv) |
| [selected-concept](selected-concept/) | [selected_fit.py](selected-concept/selected_fit.py) | Train on synthetic prompts with competing latent concepts and measure transfer to the five real tasks. | [CSV](../results/archive/Selected-concept-readout/benchmark-summary.csv) |
| [prompt-selected-readout](prompt-selected-readout/) | [predict.py](prompt-selected-readout/predict.py) | Learn which positions to pool into a single answer list using calibration prompts and transfer controls. | [CSV](../results/archive/Prompt-selected-Qwen/scores.csv) |

## Searching across tokens and layers

| Version | Code | What it tests | Results |
|---|---|---|---|
| [multiway-readout](multiway-readout/) | [prefix_evidence.py](multiway-readout/prefix_evidence.py) | Compare sampled pairs, triples and larger recipes with learned single-list pooling and unions. Several budgets are intentionally much larger than those of the KV reader. | [CSV](../results/archive/Qwen-multiway-readout/union-scores.csv) |
| [extended-prefix](extended-prefix/) | [extend.py](extended-prefix/extend.py) | Expand the visible positions and measure additional hits over the previously cached candidate set. | [CSV](../results/archive/Extended-prefix-Jpp/archived-joint-additional-hits.csv) |
| [olmo-multiway](olmo-multiway/) | [olmo_sweep.py](olmo-multiway/olmo_sweep.py) | Adapt the nearby-position and full-prefix sweeps to OLMo. Track duplicate candidates and union coverage. | [CSV](../results/archive/OLMo-multiway-readout/scores.csv) |
| [logit-multiway](logit-multiway/) | [run.py](logit-multiway/run.py) | Repeat the recipe search in raw hidden space. Audit accepted targets that already occur in the prefix. | [CSV](../results/archive/Logit-multiway-readout/scores.csv) |
| [targeted-search](targeted-search/) | [search.py](targeted-search/search.py) | Use a supplied intermediate to guide low-rank search over depth and token position. Each target may follow a different path. | [CSV](../results/archive/Targeted-readout-search/scores.csv) |
| [readout-ablation-v2](readout-ablation-v2/) | [search.py](readout-ablation-v2/search.py) | Separate temporal, spatial and joint mixtures and vary the maximum arity from one to six. | [CSV](../results/archive/Targeted-readout-search/ablation-scores.csv) |
| [guided-seven](guided-seven/) | [search.py](guided-seven/search.py) | Restore the seven-layer target-guided beam search with early stopping at an exact rank of one. Its frozen vocabulary mask belongs to this version. | [CSV](../results/archive/guided-seven/target-ranks.csv) |
| [decoy-readout](decoy-readout/) | [frozen.py](decoy-readout/frozen.py) | Compare separate searches for the target and foil with evaluation of both in the same frozen winning vector. | [JSON](../results/archive/decoy-frozen/report.json) |
| [live-readout](live-readout/) | [live.py](live-readout/live.py) | Overlap the earlier residual-state search with generation using cached features and a separate readout worker. Its timing protocol differs from the KV runs. | [CSV](../results/archive/Qwen-multiway-readout/row5-sweep-scores.csv) |
| [rank1-latency](rank1-latency/) | [run.py](rank1-latency/run.py) | Compare full and early-stopped searches on identical prompts and confirm the identities of the winners. | [JSON](../results/archive/rank1-latency/summary.json) |

## Target-blind selection and projection budgets

| Version | Code | What it tests | Results |
|---|---|---|---|
| [blind-prefix-v1](blind-prefix-v1/) | [methods.py](blind-prefix-v1/methods.py) | Select candidate readouts without intermediate labels at inference. Compare orders and budget truncation under a shared grader. | [CSV](../results/archive/blind-prefix-v1/paired-macro.csv) |
| [staged-attention-v1](staged-attention-v1/) | [pooling.py](staged-attention-v1/pooling.py) | Study attention pooling, score temperature, direction and the relative roles of mixing across time and depth. | [CSV](../results/archive/staged-attention-v1/macro.csv) |
| [route-search-v2](route-search-v2/) | [routes.py](route-search-v2/routes.py) | Evaluate fixed routes, query-dependent retrieval, learned rankers, feedback, lexical controls and methods that skip repeated output tokens. | [CSV](../results/archive/route-search-v2/selected-results.csv) |
| [qwen-sweep-v3](qwen-sweep-v3/) | [design.py](qwen-sweep-v3/design.py) | Enumerate single states and spatial, temporal and joint mixtures. Compare representation diversity and vocabulary coverage at controlled budgets. | [CSV](../results/archive/qwen-sweep-v3/recall.csv) |
| [qwen-prefix100-v1](qwen-prefix100-v1/) | [search.py](qwen-prefix100-v1/search.py) | Select at most 100 candidates from a wider hidden-state pool using attention and farthest-first selection. | [CSV](../results/archive/qwen-prefix100-v1/recall10.csv) |
| [qwen-prefix-oracle-v1](qwen-prefix-oracle-v1/) | [oracle.py](qwen-prefix-oracle-v1/oracle.py) | Score the entire fixed candidate pool offline to establish the best possible union for that pool. The oracle sees the labels. | [CSV](../results/archive/qwen-prefix-oracle-v1/exact-recall10.csv) |
| [qwen-oracle-geometry-v1](qwen-oracle-geometry-v1/) | [vectors.py](qwen-oracle-geometry-v1/vectors.py) | Measure where hits occur, how they cluster, and which distances might select informative states without a target. | [CSV](../results/archive/qwen-oracle-geometry-v1/geometry-selectors.csv) |
| [qwen-readout200-v1](qwen-readout200-v1/) | [kv.py](qwen-readout200-v1/kv.py) | Compare earlier residuals with attention contributions under a 200-list budget. Separate selection work from vocabulary projections. | [CSV](../results/archive/qwen-readout200-v1/recall10.csv) |

## KV pairs, baseline evaluation and timing

| Version | Code | What it tests | Results |
|---|---|---|---|
| [kv_pairs](kv_pairs/) | [reader.py](kv_pairs/reader.py) | Use one earlier token’s attention write and one current state per draw. This is the implementation exported by the repository root. | [CSV](../results/recall.csv) |
| [qwen-kv1000-v1](qwen-kv1000-v1/) | [extend.py](qwen-kv1000-v1/extend.py) | Extend the Qwen KV sweep to larger budgets and preserve the nested order. | [CSV](../results/archive/qwen-kv1000-v1/recall10.csv) |
| [qwen-kv-split-v1](qwen-kv-split-v1/) | [score.py](qwen-kv-split-v1/score.py) | Compare pairs alone with standalone states and mixed allocations at the same total budget. | [CSV](../results/archive/qwen-kv-split-v1/recall10.csv) |
| [live-kv-v1](live-kv-v1/) | [reader.py](live-kv-v1/reader.py) | Extract the current query, cached keys and values, then compare live execution, offline scores, interventions and suppression. | [CSV](../results/archive/live-kv-v1/live-comparison.csv) |
| [kv-block-v1](kv-block-v1/) | [core.py](kv-block-v1/core.py) | Test isolated writes against residual and MLP alternatives for the same 1,000 pairs. | [CSV](../results/archive/kv-block-v1/recall10.csv) |
| [kv-geometry-v1](kv-geometry-v1/) | [geometry.py](kv-geometry-v1/geometry.py) | Vary position and layer geometry, repeat seeds, and measure overlap across candidate sets. | [CSV](../results/archive/kv-geometry-v1/macro.csv) |
| [kv-scale-v1](kv-scale-v1/) | [methods.py](kv-scale-v1/methods.py) | Change residual and attention intervention strengths independently. Separate screening and confirmation results. | [CSV](../results/archive/kv-scale-v1/confirm-scores.csv) |
| [jr-kv-v1](jr-kv-v1/) | [fit.py](jr-kv-v1/fit.py) | Fit and score Jacobian and relevance-based baseline lenses used in the reproduction. | [CSV](../results/archive/figure1-all-v1/recall10.csv) |
| [figure1-all-v1](figure1-all-v1/) | [evaluate.py](figure1-all-v1/evaluate.py) | Score the five baseline families at seven and all eligible layers with the same frozen cohort per model. | [CSV](../results/archive/figure1-all-v1/recall10.csv) |
| [prefix-seven-v1](prefix-seven-v1/) | [plan.py](prefix-seven-v1/plan.py) | Restrict both sources to seven full-attention layers. Deduplicate draws when a short prompt exhausts the pool. | [CSV](../results/archive/prefix-seven-v1/recall10.csv) |
| [vanilla-audit](vanilla-audit/) | [check.py](vanilla-audit/check.py) | Check the public J++ evaluator against saved predictions, denominators, readout positions and tie policy. | [CSV](../results/archive/vanilla-audit/metrics.csv) |
| [depth-review](depth-review/) | [expectation.py](depth-review/expectation.py) | Analyze depth restrictions and the probability of hitting a concept at a fixed sample budget. | [CSV](../results/archive/depth-review/expected-recall.csv) |
| [l40s-depth-latency](l40s-depth-latency/) | [bench.py](l40s-depth-latency/bench.py) | Measure paired synchronous overhead for seven and all intermediate layers and the KV reader. | [CSV](../results/latency.csv) |
| [projection-timing](projection-timing/) | [benchmark_forward.py](projection-timing/benchmark_forward.py) | Inspect the separate forward-pass timing reference. Use the matched L40S table for final latency claims. | [CSV](../results/latency.csv) |
| [nolima-v1](nolima-v1/) | [beam.py](nolima-v1/beam.py) | Explore long-context retrieval with NoLiMa. The sample, target words and metric differ from the five-task benchmark. | [CSV](../results/archive/nolima-v1/results.csv) |

## Interventions

| Version | Code | What it tests | Results |
|---|---|---|---|
| [intermediate-swap](intermediate-swap/) | [swap_layers.py](intermediate-swap/swap_layers.py) | Compare fixed layer sets under the original intermediate-swap procedure. | [CSV](../results/archive/Qwen-intermediate-swap/summary.csv) |
| [three-lens-evals](three-lens-evals/) | [swaps.py](three-lens-evals/swaps.py) | Run the older search-based interventions, arithmetic and suppression controls. These predate the pair-only KV reader. | [CSV](../results/archive/swap-review/swap-audit.csv) |
| [swap-review](swap-review/) | [audit.py](swap-review/audit.py) | Audit eligibility and denominators in the original and later swap comparisons. | [CSV](../results/archive/swap-review/swap-audit.csv) |
| [kv-edge-swap-v1](kv-edge-swap-v1/) | [edge.py](kv-edge-swap-v1/edge.py) | Intervene on a current state or an isolated attention contribution and compare dense edits. | [CSV](../results/archive/kv-edge-swap-v1/grid.csv) |
| [kv-query-swap-v1](kv-query-swap-v1/) | [queries.py](kv-query-swap-v1/queries.py) | Apply selected interventions to the query and inspect per-prompt effects. | [CSV](../results/archive/kv-query-swap-v1/grid.csv) |
| [kv-allhits-v1](kv-allhits-v1/) | [plans.py](kv-allhits-v1/plans.py) | Build edits from all pairs that recover the supplied concept. Compare individual sites with whole-layer edits. | [CSV](../results/archive/kv-allhits-v1/summary.csv) |
| [kv-producer-v1](kv-producer-v1/) | [plans.py](kv-producer-v1/plans.py) | Edit the earlier block input that produced the selected key and value. Include position-zero controls. | [CSV](../results/archive/kv-producer-v1/summary.csv) |
| [kv-suffix-v1](kv-suffix-v1/) | [plans.py](kv-suffix-v1/plans.py) | Extend edits from each recovered earlier site to later positions within the layer. | [CSV](../results/archive/kv-suffix-v1/summary.csv) |
| [kv-top-sites-v1](kv-top-sites-v1/) | [plans.py](kv-top-sites-v1/plans.py) | Rank qualifying earlier inputs and cap the number of distinct sites per prompt. Compare matched random sets. | [CSV](../results/archive/kv-top-sites-v1/summary.csv) |
| [kv-strength-v1](kv-strength-v1/) | [plans.py](kv-strength-v1/plans.py) | Cross strength, site budget and random controls on the same swap cohort. | [CSV](../results/archive/kv-strength-v1/combined.csv) |
| [kv-baselines-v1](kv-baselines-v1/) | [evaluate.py](kv-baselines-v1/evaluate.py) | Compare the alternative lens directions against dense J++ and selected Prefix Lens edits. | [CSV](../results/archive/kv-baselines-v1/grid.csv) |

## Components, fitting and supervision

| Version | Code | What it tests | Results |
|---|---|---|---|
| [context-components-v1](context-components-v1/) | [candidates.py](context-components-v1/candidates.py) | Isolate attention heads, route groups, sparse MLP channels and memory features. The intervention scripts test transfer across cities and tasks. | [CSV](../results/archive/context-components-v1/olmo-heldout.csv) |
| [concept-routing-v1](concept-routing-v1/) | [representation.py](concept-routing-v1/representation.py) | Compare fixed heads with activation-conditioned routing. Replay the same selected heads with and without a marginal MLP response. | [CSV](../results/archive/concept-routing-v1/recall10.csv) |
| [arith-route-v1](arith-route-v1/) | [main.py](arith-route-v1/main.py) | Use 96 arithmetic calibration expressions to rank heads and fit signed pooling weights on frozen J++ features. | [CSV](../results/archive/arith-route-v1/summary.csv) |
| [general-pool-v1](general-pool-v1/) | [main.py](general-pool-v1/main.py) | Pool all components into a single list with task-balanced ridge regression on general prompts. | [CSV](../results/archive/general-pool-v1/held-out.csv) |
| [layer-pool-v1](layer-pool-v1/) | [worker.py](layer-pool-v1/worker.py) | Fit independent coefficients for each layer. The seven-layer and 31-layer variants share fits for common layers. | [CSV](../results/archive/layer-pool-v1/held-out.csv) |
| [tri-lens-v1](tri-lens-v1/) | [learners.py](tri-lens-v1/learners.py) | Train the binding and contrastive readers, and compare with centering earlier values using WikiText means. Includes the frozen comparison and scoring protocol. | [MD](../results/archive/tri-lens-v1/RESULTS.md) |
| [lens-failures](lens-failures/) | [audit.py](lens-failures/audit.py) | Inspect target-level failures and overlaps on OLMo. | [CSV](../results/archive/lens-failures/olmo-counts.csv) |
