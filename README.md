# Prefix Lens

**Can we recover an unspoken concept from what the model attends to?**

[Two-page paper](paper/Prefix-Lens.pdf) · [KV reader](versions/kv_pairs/reader.py) · [64-head readers](versions/tri-lens-v1/) · [All implementations](versions/) · [Saved results](results/archive/) · [Evaluation](evaluate.py)

Consider “Which continent contains the world's smallest country?” The final answer is *Europe*. The intermediate concept is *Vatican*. On this Qwen prompt, all 63 current-token J++ readouts missed Vatican in their top ten. Pairing the current state at block 25 with the attention contribution from seven tokens earlier at block 39 ranked it first.

This repository records the studies that led to Prefix Lens and the subsequent attempts to reduce its cost and test its specificity. There are three useful ways to read the results.

| Question | Most relevant comparison | Main observation |
|---|---|---|
| How much can we recover without a target at inference? | [Paper reader](#the-kv-pair-reader) | 1,000 sampled pairs reach **87.55% on Qwen** and **79.29% on OLMo**. The all-layer J++ baselines use 63 and 31 projections. |
| What survives a matched projection budget? | [Selected heads](#the-64-head-comparison) | Residual Binding reaches **78.65% vs 71.98%** at 63 Qwen projections and **61.08% vs 50.01%** at 31 OLMo projections. It uses extra calibration data. |
| Does the concept matter for the answer? | [Swaps](#intermediate-swaps) and [arithmetic](#arithmetic-and-competing-intermediates) | Selected earlier inputs can change Qwen's answer. On arithmetic, high recall can coexist with high ranks for an incorrect alternative. |

**Scope.** All numbers below come from saved experiments. A readout hit says an accepted token occurred in at least one top-ten list. It does not tell us which list to trust or establish that the model used the concept. The same evaluation prompts informed many design decisions. Treat comparisons among variants as exploratory, particularly where we report the best setting from a sweep.

## Contents

1. [Benchmark, scoring and splits](#benchmark-scoring-and-splits)
2. [Paper results](#paper-results) and [KV pair algorithm](#the-kv-pair-reader)
3. [Depth, geometry and budgets](#depth-geometry-and-budgets)
4. [Curvature, depth interpolation and single-list readers](#curvature-depth-interpolation-and-single-list-readers)
5. [Previous states and guided search](#previous-states-and-guided-search)
6. [Target-blind selection](#target-blind-selection)
7. [Attention heads and the MLP](#attention-heads-and-the-mlp)
8. [The 64-head comparison](#the-64-head-comparison)
9. [Arithmetic](#arithmetic-and-competing-intermediates), [swaps](#intermediate-swaps), [suppression and long contexts](#suppression-and-long-contexts)
10. [Latency](#latency), [reproduction](#reproducing-and-auditing-the-results) and [source guide](versions/)

## Benchmark, scoring and splits

The [released tasks](third_party/jpp_lens/data/jlens/evaluations/) contain 496 prompts before filtering. The [saved benchmark](benchmark/) fixes the evaluated prompts, visible prefix, target aliases and excluded vocabulary IDs for each model. The model must answer correctly and the target must have an accepted scoreable representation. The resulting sets differ across models. Keep comparisons paired **within** each model.

| Model | Development prompts used in the head studies | Evaluation prompts | Intermediate targets | Multihop | Multilingual | Typo | Association | Poetry |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.6-27B | 80 | 329 | 526 | 40 | 65 | 77 | 82 | 65 |
| OLMo-3-7B-Instruct | 54 | 227 | 286 | 12 | 20 | 77 | 77 | 41 |

The five rightmost columns count prompts. Across the five tasks the release contains 93, 107, 96, 102 and 98 prompts respectively before filtering. One prompt can have multiple intermediate targets. The development counts describe the actual reader calibration cohorts. Fitting a transport on general text, tuning coefficients on labeled development examples and evaluating on held-out prompts are separate stages.

The [prompt length distributions](results/archive/Qwen-OLMo-readout-comparison/prompt-length-distributions.csv) distinguish the full text from the part visible at readout. Qwen evaluation prefixes contain 6–39 tokens, median 16 and mean 16.19. OLMo prefixes contain 7–36 tokens, median 16 and mean 17.85. The prefix length controls how many distinct earlier sites can be sampled.

### What a score means

1. Decode a vector to a vocabulary score vector and apply the benchmark's fixed exclusion mask. For a token, `rank = 1 + count(scores strictly greater than its score)`. Equal scores receive the same rank. Precision and tied scores matter near the cutoff.
2. Take the best rank among accepted token IDs for each target and across the reader's lists. A target hits at `k` if this rank is at most `k`. Separate lists can recover different targets in one prompt.
3. Average binary hits over targets **within the prompt**, then average prompts within each task. Give the five task means equal weight. For example, the Qwen paper reader hits 467 of 526 targets. Its **macro** Recall@10 is 87.55%.
4. For the paper intervals, resample prompts within each task 10,000 times, holding sampled pairs fixed. Later paired intervals resample the same prompt indices for both readers. These intervals do not correct for the full history of method selection.

A **candidate** is a vector we could decode. A **vocabulary projection** scores one vector against the entire vocabulary. A **returned list** is a set of predictions supplied to the grader. Projecting 200 candidates and keeping 100 lists costs 200 projections. Ranking 10,000 candidates in hidden space and decoding 100 costs 100 projections, plus the selection work. A batched matrix multiplication may perform many projections at once.

An unguided reader constructs the same lists for every target in a prompt. A guided search can use a named concept to decide what to try next. A learned reader can still be target-blind at inference. The data used for fitting are specified below.

## Paper results

![Macro Recall@10 on Qwen and OLMo. Light bars show seven layers and dark bars show all eligible layers.](paper/recall.png)

Light bars use seven layers. Dark bars use all eligible layers. Whiskers show the 95% bootstrap intervals. [Full figures and per-task results](results/recall.csv) · [Baseline implementations](versions/figure1-all-v1/) · [J-Lens and R-Lens fitting](versions/jr-kv-v1/)

| Macro Recall@10 (%) | Qwen 7 | Qwen all | OLMo 7 | OLMo all |
|---|---:|---:|---:|---:|
| Logit Lens | 34.46 | 43.80 | 31.09 | 35.49 |
| Tuned Lens | 32.48 | 45.56 | 26.31 | 35.31 |
| J-Lens | 39.18 | 47.48 | 29.40 | 41.57 |
| R-Lens | 44.21 | 52.57 | 32.26 | 39.93 |
| J++ | 59.36 | 72.06 | 42.94 | 50.01 |
| **Prefix Lens, 1,000 pairs** | **84.51** | **87.55** | **65.92** | **79.29** |

The baseline readers project once per eligible layer at the designated current position. The seven-layer Prefix Lens row limits where both branches can come from, while retaining a budget of 1,000 draws. Restricting the source layers reduced recall by 3.03 points on Qwen and 13.37 on OLMo. The seven-layer pools also differ slightly in their indices.

Logit Lens applies the native final normalization and head to an intermediate state. Tuned Lens uses a fitted translator. J-Lens uses a Jacobian-based map, and R-Lens uses relevance propagation. J++ uses the released fitted layer maps. The baseline CSV records our evaluations, including the locally fitted baseline variants. See the [upstream attribution and pinned releases](third_party/jpp_lens/).

### Where the paper reader gains

| Model and reader, all layers | Multihop | Multilingual | Typo | Association | Poetry |
|---|---:|---:|---:|---:|---:|
| Qwen J++ | 95.00 | 83.08 | 98.70 | 51.22 | 32.31 |
| Qwen Prefix Lens | 100.00 | 92.31 | 100.00 | 79.27 | 66.15 |
| **Qwen gain in points** | **+5.00** | **+9.23** | **+1.30** | **+28.05** | **+33.85** |
| OLMo J++ | 87.50 | 45.00 | 98.70 | 9.09 | 9.76 |
| OLMo Prefix Lens | 100.00 | 90.00 | 100.00 | 45.45 | 60.98 |
| **OLMo gain in points** | **+12.50** | **+45.00** | **+1.30** | **+36.36** | **+51.22** |

Poetry has the largest gain on each model. Typo is close to saturated with all-layer J++. OLMo's multihop and multilingual estimates are especially sensitive to individual prompts. See the [visible-target audit](results/archive/Visible-target-audit/) and the [later unseen-target analysis](results/archive/tri-lens-v1/RESULTS.md) for controls on copying.

### Which J++ baseline belongs to which experiment?

The paper table uses 59.36% and 72.06% for Qwen. The historical seven-layer search used 59.28%. The later head-reader replay uses 59.53% and 71.98%. The [vanilla audit](results/archive/vanilla-audit/) and [later replay checks](results/archive/tri-lens-v1/RESULTS.md) keep these measurements separate. The [original J++ comparison](https://www.lesswrong.com/posts/nc9dHfcB22JdMzGbr/j-lens-jacobian-filtering-enables-more-faithful-workspace) reports 55.2% for seven layers. The stock replay on the 329 default evaluation items yielded 59.53%. Counting all 409 eligible prompts would include calibration examples. Use the baseline from the same run when computing a difference.

## The KV pair reader

[Implementation](versions/kv_pairs/reader.py) · [Public API](prefix_lens.py) · [Seven-layer plan](versions/prefix-seven-v1/) · [Saved ranks](results/ranks.csv)

At the visible token `t`, sample a triple `(i, j, p)`. The first source is the block output `h[i,t]`. The second source is the contribution of earlier position `p < t` to the current attention output of block `j`. The two blocks can differ. The query, keys and values for the second branch all come from block `j`.

| Zero-based indices | Qwen, 64 blocks | OLMo, 32 blocks |
|---|---|---|
| Current block `i` | 0–62 | 0–30 |
| Full-attention block `j` | 3, 7, …, 59 | 0–30 |
| Seven-layer pairs, both branches | 7, 15, …, 55 | 3, 7, …, 27 |
| Seven-layer J++ baseline | 8, 16, …, 56 | 4, 8, …, 28 |

The last block has no intermediate map. Qwen also has blocks without ordinary full attention. The sampler limits `j` to blocks with the required keys and values.

```text
For each selected attention layer j, once per current token:
    Use the current query and all visible keys, including the current key.
    For each head, softmax its scaled query–key scores over positions.
    Cache the attention weights and the projected current states that are reused.

For each sampled triple (i, j, p):
    For each head, multiply its attention weight at p by its value at p.
    Combine the heads with the model's gate, output projection and scaling.
    Map the current block output using the frozen map for i.
    Map the isolated attention contribution using the frozen map for j.
    RMS-normalize the two mapped vectors separately and take their mean.
    Apply the final model norm and vocabulary head, then the exclusion mask.
    Return this list without consulting the target.
```

Qwen gates the head values using the current token's sigmoid gate. OLMo scales the projected contribution with the gain and RMS divisor of the full attention output. A softmax over the selected token alone would always return one. The earlier KV cache provides the keys and values. Recovering the attention coefficients still requires the current query and the normalizing denominator. The historical residual stream at `p` is unnecessary for this reader.

Applying a map fitted on full block outputs to an isolated attention contribution is an approximation. This method neither projects a key directly nor treats a head contribution as a complete earlier hidden state.

The random seed is `2026121207 + prompt_index`. Sample without replacement until the pool is exhausted. For seven layers and a visible sequence of length `T` there are `49 × (T − 1)` possible triples. Repeated draws reuse an earlier score. The median number of distinct pairs in that setting is 735 on both models. The final paper method samples **pairs only**. The [older Qwen allocation comparison](results/archive/qwen-kv-split-v1/recall10.csv) separately tests seven standalone current states plus 993 pairs.

## Depth, geometry and budgets

### Nested pair budgets

These numbers use the saved best rank after the first `B` draws of the same ordering. The [CSV checker](results/check_archive.py) reproduces this table from the archived ranks.

| Model and layer pool | 100 | 200 | 300 | 500 | 1,000 |
|---|---:|---:|---:|---:|---:|
| Qwen seven | 70.98 | 76.26 | 79.10 | 82.18 | 84.51 |
| Qwen all | 76.14 | 82.92 | 84.72 | 85.90 | 87.55 |
| OLMo seven | 55.31 | 59.88 | 61.17 | 64.20 | 65.92 |
| OLMo all | 59.57 | 67.96 | 70.24 | 73.77 | 79.29 |

### How early is the signal available?

The [depth study](results/archive/depth-review/depth-recall.csv) restricts both sources to the first `D` blocks and compares `D` projected pairs against `D` individual current states. Depth is a count in this table. At depth five the highest eligible block index is four.

| Model | Depths tested below | J++ Recall@10 (%) | KV pairs at the same budget (%) |
|---|---|---|---|
| Qwen | 5 / 8 / 16 / 32 / 48 / 63 | 19.27 / 27.27 / 33.13 / 45.39 / 59.84 / 72.06 | 11.63 / 21.87 / 27.71 / 47.48 / 63.45 / 72.55 |
| OLMo | 5 / 8 / 16 / 24 / 31 | 8.16 / 12.57 / 21.44 / 41.24 / 50.01 | 3.92 / 5.39 / 18.70 / 33.21 / 44.94 |

The very early results favor current-state J++. Random pairing catches up later on Qwen. On OLMo the 31-pair reader trails the 31-layer baseline. The [expected-recall analysis](results/archive/depth-review/expected-recall.csv) separates a larger eligible pool from the chance of sampling a successful pair.

### What can replace the isolated contribution?

| Change | Qwen | OLMo |
|---|---:|---:|
| Isolated earlier contribution | 87.55 | 79.29 |
| Restrict to `j = i` | 80.00 | 75.07 |
| Attention layer below current layer | 87.47 | 76.32 |
| Attention layer above current layer | 84.57 | 78.81 |
| Add current residual and run local MLP | 74.16 | 59.20 |
| Add only the marginal MLP response | 88.66 | 79.26 |

The [geometry sweep](results/archive/kv-geometry-v1/) changes which keys, values, positions and layers contribute. Matching layers shrinks the distinct pool, especially for short prompts. Of 43 configurations, a randomized key control reached 90.53% on the first Qwen draw. None exceeded the original on OLMo. A key-layer and token-splitting variant gained 1.28 points over four new Qwen draws with a paired interval from −0.05 to +2.64. Fresh seeds measure sampling sensitivity on the same prompts.

The [block ablation](results/archive/kv-block-v1/recall10.csv) holds the 1,000 pairs fixed. If `r` is the same block's MLP input stream and `c` the isolated write, the marginal response is `MLP(r) − MLP(r − c)`, including the block's normalization convention. Qwen gained 1.12 points with a paired interval from −0.74 to +3.03. OLMo was nearly unchanged. The paper reader keeps the isolated contribution.

## Curvature, depth interpolation and single-list readers

These experiments asked whether better local approximations, extra depths or one carefully chosen vector could recover what the seven current states missed.

### H-Lens and cross-token derivatives

The [original H-Lens code](versions/h-lens/) compared linear maps, tuned decoding, relevance propagation, centered readouts and directional second derivatives. The [all-layer version](versions/hessian-all/) and [OLMo adaptation](versions/olmo-depth-hessian/) reused derivative batches for different weights.

For a local displacement `v`, the approximate change is `Jv + ½ H[v,v]`. The experiments computed directional contractions through the downstream network. They avoided storing the full output-by-input-by-input tensor. The same-token contraction can include cross-feature products. A separate mixed term uses two token positions. Its factor is one when each unordered pair is counted once. We tested the earlier-token linear term, same-token curvature, mixed curvature and combinations with a frozen first-order reader. The fitted scale multiplies the correction after the Taylor factor.

- Before scaling up we checked the directional derivative against finite differences on 30 tiny dense-model cases. The largest reported second-derivative discrepancy in the FP64 reference was 4.20 × 10⁻⁹. On 200 tiny-model points a four-pair curvature estimate had Spearman correlation 0.902 with exact curvature energy. Accurate derivatives did not guarantee a better semantic readout.
- On 217 held-out Qwen3.5-2B prompts, Logit Lens scored 21.07%, Tuned Lens 30.28%, J-Lens 35.87%, R-Lens 37.44% and J++ 35.48%. Removing the relevance-propagation component gave 35.17%.
- In the [small-model pilots](results/archive/results/main-readouts.csv), the selected curvature weight was zero. H-Lens and J++ both scored 48.86% on Qwen3-1.7B and 48.03% on its base counterpart. Forcing a nonzero correction moved them by +0.66 and −4.18 points respectively.
- The larger studies examined constant weights, signed corrections, shared and layer-specific coefficients, and mixtures of derivative terms. See [Qwen per-task comparisons](results/archive/Hessian-all-layers/per-task-hessian-comparison.csv) and [OLMo scalar curves](results/archive/OLMo-depth-and-Hessian/hessian/N16/scalar-curves.csv).
- The [per-layer study](versions/per-layer-hessian/) separated the original development split, five-fold fitting and leave-one-prompt-out fitting. In the last setting, all targets from one prompt were excluded together. Other evaluation prompts could supply labels. The original maps remained frozen. This is cross-validation of the additional coefficients.

| Qwen, one calibration sample per estimate | Frozen J++ | Shared scale | Per layer | Joint per layer |
|---|---:|---:|---:|---:|
| Original calibration, R@10 | 71.98 | 70.66 | 71.98 | 72.63 |
| Five-fold, R@10 | 71.98 | 71.98 | 72.06 | 71.91 |
| Leave one out, R@10 | 71.98 | 71.98 | 72.06 | 72.52 |
| Leave one out, R@5 | 63.91 | 63.91 | 65.72 | 66.61 |

The Qwen leave-one-out joint improvement at ten was +0.54 points with an interval of −1.35 to +2.41. OLMo's joint leave-one-out scores were 50.36% with N=1 and 50.76% with N=16, against 50.01%. The larger gains came from exploring additional representations. [Original and five-fold tables](results/archive/Per-layer-Hessian/) · [Leave-one-out tables](results/archive/Per-layer-Hessian/leave-one-out/)

### Interpolation between depth readouts

For each permitted layer pair, form intermediate readouts at weights `s / (m + 1)` for `s = 1 … m`. Keep the real endpoints in the union. A path traverses a fixed set of edges. The exhaustive nonadjacent variant uses every pair separated by at least two blocks. This gives 1,891 pairs on Qwen and 435 on OLMo. It changes the readout, with no extra transformer blocks.

| Grid | Qwen lists | Qwen R@5 / 10 / 20 | OLMo lists | OLMo R@5 / 10 / 20 |
|---|---:|---|---:|---|
| All real layers | 63 | 63.91 / 72.06 / 76.08 | 31 | 42.85 / 50.01 / 56.59 |
| Nonadjacent path, 5 interior points | 373 | 66.13 / 73.15 / 78.92 | 181 | 45.43 / 53.09 / 57.35 |
| Every nonadjacent pair, 5 points | 9,518 | 72.35 / 78.22 / 82.93 | 2,206 | 54.33 / 58.67 / 62.99 |
| Every nonadjacent pair, 10 points | 18,973 | 74.26 / 79.39 / 84.54 | 4,381 | 55.07 / 59.26 / 64.23 |
| Every nonadjacent pair, 200 points | — | — | 87,031 | 55.89 / 60.01 / 65.24 |

With five points between adjacent depths, J++ reached 72.38% on Qwen and 51.01% on OLMo. The five-point nonadjacent path reached 47.42% and 40.04% with Logit Lens, and 45.98% and 36.66% with the historical Tuned Lens fits. Sampling more different pairs bought more coverage than densifying the same small path. On Qwen, 1,000 points per path edge gave 74.25%.

[Depth implementation](versions/depth/) · [Dense pairs](versions/nonadjacent-dense/) · [Grid results](results/archive/All-nonadjacent-J++/) · [Other R@20 results](results/archive/Recall-at-20/)

### Components and learned single lists

- [Block components](results/archive/Component-readouts/summary.json) separated the residual, token mixer and MLP. Doubling the MLP write gave 71.75% on Qwen and doubling the mixer gave 72.52%. Gains over the corresponding all-layer baseline were small.
- The [head and neuron study](results/archive/Single-score-lens/meeting-pairs-qwen-v1/factorial.csv) tried to combine forward evidence and backward sensitivity. The single-score reader reached 27.68% on Qwen. Its aggregation discarded much of the coverage available from multiple lists.
- [Synthetic selected-concept fitting](results/archive/Selected-concept-readout/) tested which of two candidates was relevant. Transfer to the main benchmark was weak. [Prompt-selected readers](versions/prompt-selected-readout/) and [learned pooling](results/archive/Qwen-multiway-readout/) were evaluated separately from their unions with other lists.
- A learned Qwen reader scored 57.34% alone. Adding that one list to the 63 original lists gave 83.42%. A later full-prefix reader gave **65.70% with one list** on the original cohort and 57.92% on 60 additional prompts. A list with lower standalone recall can still recover targets that the other lists miss.

## Previous states and guided search

### Large sweeps over actual hidden states

We cached intermediate states at visible positions, transported them to a shared space and tried many mixtures. Spatial mixtures vary layer at a fixed position. Temporal mixtures vary position within a layer. Joint mixtures vary both. These studies require earlier residual states, whereas the paper's KV reader extracts attention contributions from cached keys and values.

| Historical search, best hit across lists | Qwen J++ | OLMo J++ | Qwen Logit | OLMo Logit |
|---|---:|---:|---:|---:|
| Row 4, real states plus sampled mixtures and selected earlier positions | 87.21 | 81.06 | 68.46 | 67.50 |
| Row 5, extend coverage to the entire visible prefix | 92.46 | 87.99 | 80.14 | 80.11 |

Qwen row 4 used 10,492 lists per prompt. The combined sweeps used a median of 16,332. Adding the separately learned full-prefix list gave **95.00%** and recovered 505 of 526 targets. The union contained a median of 4,692 distinct candidate tokens. That score describes the union of many opportunities to find the label. A user given a single list would see a different result.

[Per-task results for both models](results/archive/Qwen-OLMo-readout-comparison/recall10-by-task.csv) · [Qwen sweep](results/archive/Qwen-multiway-readout/) · [OLMo sweep](results/archive/OLMo-multiway-readout/) · [Logit sweep](results/archive/Logit-multiway-readout/) · [Additional prefix hits](results/archive/Extended-prefix-Jpp/) · [Visibility checks](results/archive/Visible-target-audit/)

### Seven-layer target-guided beam search

[Search code](versions/guided-seven/search.py) · [Target-level ranks](results/archive/guided-seven/target-ranks.csv) · [Arity and component ablations](results/archive/Targeted-readout-search/ablation-scores.csv)

For a supplied target such as *Brazil*, the algorithm asks which state or combination makes that target rank highest. Cache every eligible state's vocabulary scores. Search single states, then current-to-earlier pairs. Keep up to four parent tuples with distinct top-ten token sets. Extend each with one unused earlier state, deduplicate and repeat through six contributors. Scores are summed in FP32 with equal coefficients. The historical search resolves equal scores using token IDs. It can return different winners for two targets in one prompt.

| Seven-layer ablation | Qwen | OLMo |
|---|---:|---:|
| Current token, seven individual states | 59.28 | 42.94 |
| Current token, include mixtures across layers | 63.97 | 49.05 |
| Any visible position, single states only | 75.63 | 69.00 |
| Current plus four previous positions, newly searched mixtures | 79.94 | 73.01 |
| Full visible prefix, up to six contributors | **93.85** | **89.03** |

| Allowed lookback | Qwen pairs | Qwen up to six | OLMo pairs | OLMo up to six |
|---|---:|---:|---:|---:|
| One token | 68.35 | 68.59 | 53.04 | 55.72 |
| Two | 71.92 | 72.78 | 58.78 | 61.54 |
| Four | 75.86 | 78.31 | 62.86 | 67.60 |
| Eight | 78.09 | 84.17 | 69.04 | 77.03 |
| Sixteen | 80.00 | 88.64 | 71.32 | 84.35 |
| Full visible prefix | 81.10 | 93.85 | 72.10 | 89.03 |

The window table filters candidates retained by the original unrestricted search. The independent four-token search above can choose different parents. Same-layer temporal pairs reached 76.45% on Qwen and 63.49% on OLMo. Allowing at least two layers reached 81.10% and 70.60%. Through six states, the corresponding same-layer scores were 78.73% and 71.78%. Different-layer mixtures reached 93.85% and 89.03%. The [ablation implementation](versions/guided-seven/ablations.py) spells out the window and layer restrictions.

**Early stopping.** Finish a round and stop when the target reaches rank one in a specific readout. Ties across rounds favor smaller mixtures, so later candidates cannot replace the winner. The [paired timing audit](results/archive/rank1-latency/summary.json) preserved rank, sites and weights for all 526 Qwen and 286 OLMo targets. Mean candidates dropped from about 2,017 to 778 and 2,551 to 1,396 respectively. Median counts went from 1,304 to 105 and 1,971.5 to 774.5. On an RTX A5000 with cached states, mean query latency fell from 32.32 to 25.62 ms on Qwen and from 16.51 to 12.27 ms on OLMo.

**Frozen decoys.** Search for the designated concept, freeze the winner and read both it and its competitor in that same vector. On 90 released prompts, the target ranked strictly above the foil in 88, 89 and 90 cases on Qwen, and 79, 83 and 90 on OLMo for vanilla, prefix singles and full mixtures. Selecting a vector for the known target creates an advantage even when the foil gets no separate search. [Frozen comparison and reciprocal cases](results/archive/decoy-frozen/report.json) · [Decoy code](versions/decoy-readout/)

## Target-blind selection

We next constrained the number of projected vectors and hid the evaluation target from the selector. The methods used fixed orders, attention pooling, temperature sweeps, farthest-first selection, learned routing, feedback from earlier readouts and coverage of new vocabulary items. These studies count both the projections spent choosing lists and the lists eventually returned.

### Pooling, feedback and repeated guesses

| Historical method | Qwen | OLMo | Interpretation |
|---|---:|---:|---|
| Staged attention, J++ seven layers | 76.19 | 66.02 | Best recorded 100-list setting per model |
| Staged attention, J++ all layers | 78.91 | 64.85 | Best recorded 100-list setting per model |
| Staged attention, Logit Lens all layers | 60.15 | 54.74 | Same final list count |
| Calibration-selected prefix search | 81.63 | 71.27 | Up to 200 projections and 100 unchanged lists |
| Same-layer lookback with a context score | 90.80 | 82.63 | Skip repeated guesses |
| Add the learned spelling cue | 92.89 | 84.09 | Skip repeated guesses |
| Learned ranker | 93.24 | 80.49 | Skip repeated guesses |

When repeated tokens are skipped, lower-ranked guesses fill the vacated slots. This expands the set of distinct guesses. It changes the retrieval task and can improve coverage even with the same seven source vectors. We keep that series separate from unmodified top-ten lists. The broader routing study recorded 457 policies and controls per model. Its retrospective maxima are optimistic. Feedback also introduces sequential decisions across readouts.

[Initial blind methods](versions/blind-prefix-v1/) · [Staged attention scores](results/archive/staged-attention-v1/macro.csv) · [Routing and retrieval](versions/route-search-v2/) · [Selected results](results/archive/route-search-v2/selected-results.csv)

### What to project when candidates are cheap

Farthest-first selection repeatedly picks the candidate farthest from its closest selected neighbor. It favors coverage in representation space. Vocabulary coverage selects predictions that add previously unseen vocabulary IDs and must first obtain their scores. These two selection costs differ.

- The [Qwen allocation sweep](results/archive/qwen-sweep-v3/recall.csv) varied lookback, arity, single-state allocation and spatial, temporal and joint mixtures. Best observed scores at **10, 30, 50 and 100 returned lists** were 67.66%, 77.53%, 80.53% and 82.52%. The last three used vocabulary coverage over larger pools. A cap on returned lists alone understates compute.
- In a [10,000-candidate pool](results/archive/qwen-prefix100-v1/recall10.csv) with **100 total projections**, uniform selection reached 77.69%, farthest-first 75.44%, current-query attention 68.26% and all-query attention 63.20%. The [offline oracle](results/archive/qwen-prefix-oracle-v1/exact-recall10.csv) scored the whole pool and measured 91.80% coverage. That number uses the labels to identify successes.
- The [geometry analysis](results/archive/qwen-oracle-geometry-v1/) examined the positions and distances of successful candidates. At [200 projections and 200 lists](results/archive/qwen-readout200-v1/recall10.csv), Qwen reached 82.30% with farthest-first single states and 82.75% with the earlier uniform KV variant. The prompt-geometry cross-validation entry reached 83.80%. Its validation design differs from a single frozen reader.

The controlled selector results motivated the move to individual attention contributions and then to fixed head banks. Simply enlarging the hidden-state pool did not make an attention-weight heuristic find its best candidates.

## Attention heads and the MLP

### A routing example on OLMo

“The language spoken in the country where São Paulo is located is” elicits *Portuguese*. Neither *Brazil* nor *Mexico* occurs in the prompt. At layer 4, J++ ranked Brazil second at *Paulo* and 3,012th at the final *is*. Brazil entered the last token's top ten at layer 26.

We paired the prompt with a Cancun version that elicits *Spanish* and exchanged earlier keys and values while retaining the receiving query. Layer 15 head 16 gave the city 88.5% of its attention. Replacing its inputs moved the Spanish-minus-Portuguese logit gap by −0.25. Layer 21 head 18 put 28.5% on the city but moved the gap by +1.75. Neither changed the top prediction alone. Exchanging eight heads selected on Cairo and Moscow changed the gap from −4.69 to +9.00 and switched the prediction to Spanish.

Attention mass alone was a poor guide to intervention effect in this example. The [routing, recombination and transfer tables](results/archive/context-components-v1/) preserve the city and task controls. These small examples motivate a mechanism and leave open how widely it generalizes.

### Groups, memory and pooling

The [component experiments](versions/context-components-v1/) extracted selected heads, head groups, sparse MLP features, current-state controls and accumulated information across layers. Grouping means summing selected heads' contributions through their respective columns of the attention output projection. It produces one vector for the group. It does not append more vocabulary guesses per head.

| OLMo reader | Lists | Macro Recall@10 |
|---|---:|---:|
| Calibration-selected single J++ layer, block 23 | 1 | 28.14 |
| Pooled attention | 1 | 24.77 |
| Pooled attention and current states | 1 | 31.90 |
| Seven-layer J++ | 7 | 42.94 |
| Attention and current state fitted per layer | 7 | 39.70 |
| All-layer J++ | 31 | 50.01 |
| Attention fitted per layer | 31 | 41.84 |
| Attention and current state fitted per layer | 31 | 57.65 |
| Current states with a sparse MLP component | 62 | 54.36 |
| Current states with a selected attention component | 62 | 58.80 |
| Current states with the running memory component | 62 | 60.74 |

The group heuristic selects eight heads per layer using both the magnitude of the write and the concentration of attention over earlier positions. Those eight can change with the prompt. The group alone reached 32.94%. The improvement to 58.80% came from retaining the 31 original lists as well.

[Single-list fitting](versions/general-pool-v1/) · [General scores](results/archive/general-pool-v1/held-out.csv) · [Layer-wise fitting](versions/layer-pool-v1/) · [Layer-wise scores](results/archive/layer-pool-v1/held-out.csv) · [Component scores](results/archive/context-components-v1/olmo-heldout.csv)

### Selecting informative heads

For a head at block `j`, sum the current query's attention-weighted values over **all strictly earlier positions**, keeping the current token in the attention denominator. Project that head into the residual stream. The paper's sampled pair isolates one earlier position across heads. The selected-head reader isolates one head across earlier positions. It pairs this vector with the current state of its own block.

Using 66 calibration targets across 54 OLMo prompts and 127 across 80 Qwen prompts, greedily add the head that covers the most remaining intermediate concepts under task-balanced weights. Freeze the order for evaluation. The context-dependent alternative upweights calibration examples in a similar activation cluster. The original head selection included a marginal MLP response.

| Routing study, 64 projections | OLMo | Qwen |
|---|---:|---:|
| Earlier random-pair comparison | 55.41 | 72.86 |
| Fixed heads, attention and marginal MLP decoded separately | 51.68 | 66.41 |
| Context-dependent heads, separate lists | 49.21 | 64.58 |
| Context-dependent mix using native decoding | 62.76 | 58.49 |
| Context-dependent mix with J++ maps | 63.10 | 77.82 |
| Fixed mix with J++ maps | 63.47 | 77.48 |

The fixed orders for [OLMo](results/archive/concept-routing-v1/fixed-mix-heads.csv) and [Qwen](results/archive/concept-routing-v1/qwen/fixed-mix-heads.csv) span 20 OLMo layers and 13 Qwen layers. Of 64 heads, 51 on OLMo and 52 on Qwen lie in the second half of the network. Qwen has fewer eligible full-attention blocks. The [routing code](versions/concept-routing-v1/) also records prompt-specific head choices, conditional selection and controls.

### Does the MLP contribution help?

The first routing comparison fitted separate orders for different variants. To isolate the MLP term, the [paired ablation](results/archive/concept-routing-v1/mlp-ablation.csv) froze the same heads, prompts and budget and toggled the current block's marginal response. The effect varied by model.

| Same 64 heads | Without marginal MLP | With marginal MLP | Change in points |
|---|---:|---:|---:|
| OLMo | 63.89 | 64.22 | +0.33 |
| Qwen | 78.56 | 77.48 | −1.08 |

Removing the extra MLP evaluation retained most of the score. The newer readers use this simpler inference path. The original selection used the MLP feature during development. The later Qwen replay of the simpler mixture scored 78.62%, with four target hit decisions changing relative to the archived run.

## The 64-head comparison

[Method, tensor shapes and fitting](versions/tri-lens-v1/) · [Complete tables, paired intervals and controls](results/archive/tri-lens-v1/RESULTS.md) · [OLMo target ranks](results/archive/tri-lens-v1/olmo/target_ranks.csv) · [Qwen target ranks](results/archive/tri-lens-v1/qwen/target_ranks.csv)

The 64 selected heads are shared across these readers. Call the transported and independently RMS-normalized current state `h` and the earlier-position contribution `c`. The base vector is `(h + c) / 2`. One vector is projected per selected head. Choosing the heads at inference costs no vocabulary projections. The budget cap was 100 per reader and prompt.

| Reader | What changes | What is fitted beyond the frozen maps |
|---|---|---|
| [Head mix](versions/tri-lens-v1/contextual.py) | Decode the base vector | Head order selected on labeled development examples |
| [Contextual Residual](versions/tri-lens-v1/contextual.py) | Subtract each token's usual value before pooling the prefix | Shared head order and token means from 1,000 WikiText passages |
| [Binding](versions/tri-lens-v1/binding.py) | Decode `U((P h) ⊙ (Q c))` | Three shared rank-96 factors |
| [Residual Binding](versions/tri-lens-v1/binding.py) | Add that learned interaction to the base vector | A separate supervised fit with the output factor initialized to zero |
| [Implicit Concept](versions/tri-lens-v1/implicit.py) | Learn a correction from the full bank of current states and head contributions | A matrix trained on pairs with different intermediates and the same final answer |

**Residual Binding does train additional parameters.** The factors contain `3 × 96 × hidden_width` weights. The base model and J++ maps stay frozen. OLMo uses 54 general and 96 arithmetic calibration prompts. Qwen uses 80 general and 40 arithmetic prompts. Implicit Concept uses 148 and 79 same-answer training pairs respectively. The [training objective](versions/tri-lens-v1/learners.py) uses correct-versus-alternative margins, an alignment penalty and 12 epochs of AdamW.

### Matched budget and full bank

| Reader | OLMo 7 | OLMo 31 | OLMo 64 | Qwen 7 | Qwen 63 | Qwen 64 |
|---|---:|---:|---:|---:|---:|---:|
| Current-state J++ | 42.94 | 50.01 | — | 59.53 | 71.98 | — |
| Original head mix | 42.37 | 59.85 | 63.89 | **60.34** | 78.62 | 78.62 |
| Contextual Residual | 38.45 | 59.02 | **65.98** | 58.60 | 76.47 | 76.47 |
| Binding alone | 4.08 | 5.07 | 6.58 | — | — | — |
| Residual Binding | **45.80** | **61.08** | 65.72 | 58.20 | **78.65** | **78.65** |
| Implicit Concept | 36.32 | 57.12 | 63.39 | 58.44 | 77.18 | 77.18 |

**The 65.98% OLMo result uses 64 projections from 20 distinct layers.** Seven projections take the first seven heads from the frozen order, spanning six layers on each model. The 31 and 63 projection rows truncate the same bank. J++ uses one vector per selected block. Projection counts match at these cutoffs, while feature extraction, source depth and supervision can still differ.

The prespecified transfer rule advanced OLMo readers exceeding all-layer J++ by at least ten points with a positive lower bound on the paired interval. Contextual Residual, Residual Binding and Implicit Concept passed. Standalone Binding failed. The base mix already cleared the threshold, so the harder comparison is against that same 64-head mix.

- **OLMo** gained 2.09 points with centering, paired 95% interval [+0.26, +4.14], and 1.83 with Residual Binding [+0.33, +3.32]. Implicit Concept lost 0.50 points.
- **Qwen** gained 0.02 points with Residual Binding [−2.47, +2.55]. Centering lost 2.15 and Implicit Concept lost 1.44. The evidence supports much of the gain coming from the head mix itself.

### Where the smaller readers improve

| Model and reader | Multihop | Multilingual | Typo | Association | Poetry |
|---|---:|---:|---:|---:|---:|
| OLMo all-layer J++ | 87.50 | 45.00 | 98.70 | 9.09 | 9.76 |
| OLMo head mix | 100.00 | 75.42 | 92.21 | 29.87 | 21.95 |
| OLMo Contextual Residual | 100.00 | 77.08 | 94.81 | 31.17 | 26.83 |
| Qwen all-layer J++ | 95.00 | 82.69 | 98.70 | 51.22 | 32.31 |
| Qwen head mix | 95.00 | 89.23 | 97.40 | 56.10 | 55.38 |
| Qwen Residual Binding | 97.50 | 97.69 | 96.10 | 57.32 | 44.62 |

We excluded targets with accepted IDs in the visible prefix, then also removed those seen as labels or alternatives in calibration. On this stricter subset, OLMo scored 47.89% with J++, 63.26% with the head mix and 64.88% with centering. Qwen scored 72.86%, 81.52% and 78.95% respectively. This check reduces literal overlap. It leaves other lexical and task-specific cues possible. [Subset definitions and all methods](results/archive/tri-lens-v1/RESULTS.md) · [OLMo failure audit](results/archive/lens-failures/)

## Arithmetic and competing intermediates

A prompt such as `(2 + 3) × 4` has intermediate 5. An alternative computation might retrieve 12 from `3 × 4`. We test whether a reader recovers 5 and whether it ranks at least as high as 12. The final answer, 20, is a separate quantity.

For each prompt, take the best accepted rank for each number across the same bank of lists. These two minima may come from different lists. **A win requires `correct_rank ≤ 10` and `correct_rank ≤ foil_rank`.** Ranks (2, 7) and (2, 2) win. Ranks (8, 3) and (11, 11) lose. Ties in the top ten count as wins. We adopted this comparison after examining OLMo results. The strict counts remain in the archive.

### Earlier OLMo fit on arithmetic

This is the arithmetic-specific experiment. We reused frozen all-layer J++ features and fitted **head rankings and signed pooling coefficients** on a separate set of 96 arithmetic expressions arranged in 48 pairs. For the head mixtures, calibration chooses the ordering and the two vector weights stay equal. A separate one-list reader solves a ridge-regularized system on target-minus-foil margins to learn signed weights. The underlying J++ maps were held fixed. The archive distinguishes an arithmetic-fitted reader, an all-layer J++ baseline and a general reader transferred to arithmetic.

| OLMo reader on the 55 released prompts | Lists | Correct in top ten | Wins including ties | Strict wins | Tied wins |
|---|---:|---:|---:|---:|---:|
| Logit Lens | 31 | 49 | 38 | 33 | 5 |
| Frozen J++ | 7 | 37 | 33 | 33 | 0 |
| Frozen J++ | 31 | 43 | 38 | 36 | 2 |
| Fitted current-state pool | 1 | 17 | 17 | 17 | 0 |
| Fitted combined pool | 1 | 38 | 34 | 34 | 0 |
| Fitted head mix | 31 | 49 | 41 | 39 | 2 |
| Fitted head mix | 64 | 51 | 43 | 39 | 4 |
| Sampled Prefix Lens | 64 | 51 | 39 | 32 | 7 |

[Earlier fit](versions/arith-route-v1/) · [Saved coefficients](results/archive/arith-route-v1/weights.csv) · [Per-prompt ranks](results/archive/arith-route-v1/per-prompt.csv) · [Recount with the current rule](results/archive/arith-route-v1/wins-at-10.csv) · [Original metrics](results/archive/arith-route-v1/summary.csv)

The older `win` field uses a different comparison. The recount above applies today's top-ten condition and tie rule to the archived ranks. No weights were changed. The general layer-wise OLMo fit, trained without the arithmetic-specific labels, recovered 36/55 versus 43/55 for J++.

### New head readers

The 55 [released arithmetic items](third_party/jpp_lens/data/jlens/evaluations/lens-eval-order-ops.json) are separate from the general benchmark. Qwen splits many numerals. We accept whole single-token aliases under the arithmetic synonym table. Qwen has 54 scoreable correct numbers and 52 scoreable comparisons. Missing competitors are excluded from win denominators. OLMo has 55 of each.

| Reader | OLMo recall | OLMo wins | Tied wins | Qwen recall | Qwen wins | Tied wins |
|---|---:|---:|---:|---:|---:|---:|
| All-layer J++ | 43/55 | 38/55 | 1 | 45/54 | 35/52 | 4 |
| Head mix, 64 | 50/55 | 38/55 | 3 | 48/54 | 34/52 | 10 |
| Contextual Residual, 64 | 48/55 | **41/55** | 6 | 45/54 | 31/52 | 9 |
| Binding alone, 64 | 20/55 | 17/55 | 3 | — | — | — |
| Residual Binding, 64 | **53/55** | 40/55 | 12 | **53/54** | **37/52** | 19 |
| Implicit Concept, 64 | 49/55 | 38/55 | 2 | 48/54 | 36/52 | 13 |

The two arithmetic tables are independent replays. For example, the OLMo J++ win total was 38 both times, with two ties in the earlier archive and one in the later archive. At matched projection counts, Residual Binding won 39/55 on OLMo and 37/52 on Qwen. With 64 lists, its strict wins were only 28 and 18. The many ties are central to interpreting its high recall.

### Paired checks

Reverse the required intermediate across two prompts and require a win in both directions. A harder control keeps the final answer fixed. OLMo Residual Binding won 26/40 different-answer pairs and 16/40 same-answer pairs. Of those wins, 23 and 11 involved at least one tie. J++ won 9/40 and 7/40. On Qwen, Residual Binding won 10/17 and 6/13, versus 7/17 and 4/13 for J++. A small geography check uses four city pairs in two phrasings each, holding the continent fixed. Sample sizes are too small for broad conclusions.

[OLMo controls](results/archive/tri-lens-v1/olmo/controls.csv) · [Qwen controls](results/archive/tri-lens-v1/qwen/controls.csv) · [Pair generation](versions/tri-lens-v1/matched.py) · [Full arithmetic and geography results](results/archive/tri-lens-v1/RESULTS.md)

## Intermediate swaps

Suppose a prompt elicits *Portuguese* via the concept *Brazil*. Can changing the representation of *Brazil* toward *Mexico* make the model predict *Spanish*? This is a causal intervention with a specified source and replacement. The readout benchmark asks whether a concept can be recovered from an unmodified computation.

### Eligibility and edit

- The [swap release](third_party/jpp_lens/data/jlens/experiments/probe-swap.json) has 90 prompts. The Qwen top-one analysis keeps 67 with a usable intervention and a clean first-ranked source answer. Success means the replacement **answer** ranks first after the edit.
- The top-five analysis also requires the replacement answer to start outside the top five. This leaves 58 Qwen prompts. A top-five success means the replacement enters the top five. The top-one analysis does not impose that exclusion.
- For each edited layer, form the two concept directions in hidden-state coordinates. With those directions as the columns of `A`, use the pseudoinverse to compute joint least-squares coordinates. Record `a_clean = A⁺ h_clean` on the original pass. Earlier edits can change the current state, so recompute `a_live = A⁺ h_live` during intervention. The [implemented update](versions/kv-strength-v1/evaluate.py) is **`h_live + A (s × swap(a_clean) − a_live)`**. It retains the live component outside the plane. Strength scales the swapped clean coordinates. At unit strength the two original coefficients simply trade places. This joint projection accommodates correlated directions.
- Dense baselines edit every noninitial prompt position at the designated layers. Local variants use positions recovered for that prompt. Selection uses the original concept, so this experiment is target-aware even when the bank of pairs was sampled without labels.

[Original layers](versions/intermediate-swap/) · [Earlier search edits](versions/three-lens-evals/) · [Eligibility and saved-rank audit](results/archive/swap-review/swap-audit.csv) · [Upstream intervention code](third_party/jpp_lens/src/workspace_lens/interventions/)

### What we tried

| Qwen intervention family | Top-one successes out of 67 | What changed |
|---|---:|---|
| Historical dense seven layers | 43 | Strength 2 in the original replay |
| Historical dense 63 layers | 38 | Strength 1 |
| Middle 32 layers | 39 | Strength 1 |
| Dense layers chosen by guided search | 29 / 34 | Best over the original grid for the seven-layer / all-layer searches |
| Only the exact sites in the guided winner | 12 / 13 | Up to six states from seven layers or three from all layers |
| Unscaled isolated attention edit | 0 | Final query, every eligible query or later queries alone |
| Earlier block outputs recovered by successful pairs | 44 | Local edits at strength 4 |
| Inputs generating the recovered keys and values | 43 | Local edits at strength 4 |
| Suffix from each recovered position | 39 | Best earlier-input and output variants in the suffix study |
| Up to 50 selected earlier inputs | 46 | Strength 8 in the expanded sweep |

We tested unit weights, weights derived from the winning mixtures, single contributors, all selected contributors, edits across selected layers, position-zero variants, and controls using other positions or directions. Recovering a concept at a site did not guarantee that editing that site alone would redirect the answer. A historical live selector used `T − lag` for a sequence of length `T`. This could select the current position for lag one. The corrected selector uses `T − 1 − lag` and 1,000 pairs. Keep the earlier 993-pair live results separate.

[Attention contributions](results/archive/kv-edge-swap-v1/) · [Query positions](results/archive/kv-query-swap-v1/) · [Independent scales](results/archive/kv-scale-v1/) · [All hits](results/archive/kv-allhits-v1/) · [Earlier inputs](results/archive/kv-producer-v1/) · [Suffix edits](results/archive/kv-suffix-v1/) · [Top sites](results/archive/kv-top-sites-v1/)

### How many sites matter?

Rank every eligible earlier `(j, p)` site by the best original-concept rank of a supporting pair. Keep unique sites with a top-ten hit. Break ties by the first occurrence in the saved draw. For budget `b`, edit `min(b, qualifying sites)`. The producer input is the preceding block output that supplies the key and value at `j, p`. The output variant edits the state after block `j`. The random control uses the same count of distinct sites.

| Site budget at strength 8 | Mean states edited | Selected inputs | Random inputs | Selected outputs | Random outputs |
|---|---:|---:|---:|---:|---:|
| 5 | 5.00 | 19 | 9 | 18 | 10 |
| 10 | 9.88 | 31 | 17 | 30 | 19 |
| 20 | 19.04 | 40 | 26 | 36 | 28 |
| 50 | 44.52 | 46 | 37 | 43 | 38 |
| All qualifying | 112.72 | 42 | 39 | 40 | 37 |

Entries are successes out of 67. The [full strength table](results/archive/kv-strength-v1/combined.csv) preserves every budget and control. The original comparison used strengths 0.5, 1, 2 and 4. Additional studies included 0.25, 0.75, 1.5, 3, 5, 6, 8, 10 and 12. Only compare methods at the strengths actually present in a particular table.

### Paper comparison

| Method | Best top-one success | Mean hidden states edited | Strength at reported peak |
|---|---:|---:|---:|
| Logit Lens | 22.39% | 104.37 | 4 |
| Tuned Lens | 17.91% | 104.37 | 3 |
| J-Lens | 52.24% | 104.37 | 1 |
| R-Lens | 52.24% | 104.37 | 1 |
| J++ seven layers | 62.69% | 104.37 | 2 |
| J++ all layers | 58.21% | 939.36 | 1 |
| Prefix Lens, up to 50 inputs | **68.66%** | **44.52** | 8 |

The [paper comparison](results/swaps.csv) records 42/67 for seven-layer J++. The [earlier strength study](results/archive/kv-strength-v1/combined.csv) records 43/67. We keep each with its original controls. Strengths were chosen on these same prompts. At strength 2 the selected inputs scored 31/67, below dense J++. The reported peak uses 57.3% fewer locations on average but a larger strength. These measurements support the feasibility of a more localized edit. They do not establish superior causal localization on new prompts.

The older [OLMo direct sweep](results/archive/live-kv-v1/direct-swap-grid.csv) has 25 eligible top-one prompts. At strength 1 the 31-layer baseline got 8/25 and the seven-layer baseline 5/25. The [small Qwen3.5-2B pilot](results/archive/results/R5/Qwen3.5-2B/probe_swap_best_scale.csv) had 35 eligible prompts. J-Lens and J++ each reached 16, R-Lens 15 and Logit Lens 7. These cohorts are separate from the Qwen3.6-27B sweep.

## Suppression and long contexts

### Directed modulation

The [suppression implementation](versions/live-kv-v1/suppression.py) uses the [saved task inputs](third_party/jpp_lens/data/experiment-snapshots/directed-modulation.json). Pair 22 topics with 20 carrier cases. Compare instructions to focus on the topic, suppress it, mention it neutrally or omit it. The model is asked to copy a carrier sentence. Teacher forcing holds that continuation fixed. Only copied response positions can be sampled. The instruction and first occurrence of the carrier remain causal context. The historical 1,000-list budget includes individual states and sampled pairs across the copied response.

| Model and reader, final measured depth | Focus | Suppress | Neutral | No topic |
|---|---:|---:|---:|---:|
| Qwen J++, layer 56 | 69.55 | 10.91 | 18.64 | 0.91 |
| Qwen historical KV | 92.05 | 54.55 | 67.50 | 32.50 |
| OLMo J++, layer 28 | 10.00 | 1.14 | 4.32 | 1.14 |
| OLMo historical KV | 48.18 | 18.64 | 18.18 | 8.18 |

Each cell is the percentage of 440 cases with a top-ten hit under that condition. The KV reader also increases hits when the target is absent. Focus-minus-suppression is 58.64 points for Qwen J++ and 37.50 for its KV comparison, versus 8.86 and 29.55 on OLMo. Compare separation across conditions before interpreting absolute hit rates. In a separate ablation, the category directions were projected out at layers 16–28 on Qwen and 8–14 on OLMo. KV focus and suppression hit rates then fell to 85.68% and 43.41% on Qwen and to 27.73% and 14.77% on OLMo. [Qwen](results/archive/live-kv-v1/qwen-suppression.csv) · [OLMo](results/archive/live-kv-v1/olmo-suppression.csv)

### NoLiMa

The [long-context pilot](versions/nolima-v1/) evaluates 100 examples per model and reports retrieval of a target and an absent decoy. These are different inputs and a different evaluation from the five-task benchmark.

| Reader | Qwen target / decoy (%) | OLMo target / decoy (%) |
|---|---:|---:|
| All-layer J++ at current token | 0 / 0 | 0 / 0 |
| All-layer J++ across the visible prefix | 100 / 79 | 86 / 43 |
| KV, 1,000 draws | 46 / 41 | 7 / 4 |
| KV, 10,000 draws | 97 / 82 | 51 / 17 |
| KV, 40,000 draws | 100 / 99 | 77 / 35 |

On this sample the underlying models answered 57/100 and 5/100 correctly. Increasing the number of lists can make even an absent decoy easy to retrieve. The [complete table](results/archive/nolima-v1/results.csv) includes answer-conditioned subsets and cutoffs 1, 5 and 10.

## Latency

The [L40S benchmark](versions/l40s-depth-latency/) compares synchronous additions to the same cached decoding step. Ten prompts with three repeats each give 30 paired steps per mode. Prefill is excluded. Qwen uses two L40S GPUs for the model and reader together. OLMo uses one. The measurement gives the cost of probing at one position.

| Model and mode | Mean total ms | Median total ms | Mean added ms | Median added ms | Mean added / normal step |
|---|---:|---:|---:|---:|---:|
| Qwen normal | 101.56 | 101.24 | — | — | — |
| Qwen J++ seven | 107.33 | 107.16 | 5.78 | 5.90 | 0.057 |
| Qwen J++ all 63 | 118.36 | 117.95 | 16.80 | 16.70 | 0.165 |
| Qwen Prefix Lens 1,000 | 161.77 | 161.59 | 60.21 | 60.19 | 0.593 |
| OLMo normal | 24.49 | 24.42 | — | — | — |
| OLMo J++ seven | 27.38 | 27.32 | 2.89 | 2.93 | 0.118 |
| OLMo J++ all 31 | 30.67 | 30.66 | 6.18 | 6.20 | 0.252 |
| OLMo Prefix Lens 1,000 | 56.42 | 54.92 | 31.94 | 30.49 | 1.304 |

[Timing data](results/latency.csv). The median added time is the median of paired differences. KV reuse avoids saving every earlier block output, but computing attention weights, transferring vectors, projecting to vocabulary and selecting top tokens still cost time. Overlapping work with generation or probing only occasionally could reduce observed overhead. These measurements establish neither zero overhead nor throughput for a long generation monitored at every position. There is no equivalent latency measurement here for the new 64-head readers.

## Reproducing and auditing the results

### Check the saved scores without a model

From the root of the repository, use Python 3.12. The checker reads the existing CSVs, verifies cohort sizes and task averages, and recounts the arithmetic wins, ties and reciprocal controls. It needs no model, cluster or network connection.

```bash
python results/check_archive.py
```

[Archive guide](results/archive/) · [Score table](results/recall.csv) · [Per-target ranks](results/ranks.csv) · [Version index](versions/README.md)

### Reproduce the paper reader

The maintained evaluator uses Python 3.12 and BF16-capable CUDA hardware. Model and frozen-map revisions are pinned in [evaluate.py](evaluate.py). The evaluator downloads them on demand. Qwen splits across two visible GPUs when available and stages transfers through host memory. OLMo runs on one. The separate unit tests use small random models and saved ranks.

```bash
python -m pip install -r requirements.txt
python -m unittest -v

python evaluate.py qwen --output runs/qwen.json
python evaluate.py olmo --output runs/olmo.json
python evaluate.py qwen --layers 7 --output runs/qwen-seven.json
python evaluate.py olmo --layers 7 --output runs/olmo-seven.json
```

Use `--budget 100` for a smaller draw. The [public module](prefix_lens.py) re-exports the [versioned implementation](versions/kv_pairs/reader.py). Its `read_step` accepts a single unpadded current token and a populated KV cache. It advances the cache once and returns the model output and readout vectors. The visible prefix must fit the chosen attention windows. The paper's Qwen recall run used saved contributions. The maintained evaluator reconstructs them from the live cache. Hardware, batching and BF16 rounding can change individual ranks.

### Historical implementations and limits

Each study has a directory under [versions](versions/) with a source map and a link to its evidence. Shared J++ code, data, release links and attribution remain under [third_party/jpp_lens](third_party/jpp_lens/). The archive preserves research implementations and compact results. Some historical collectors depend on original feature caches, model snapshots, calibration artifacts and directory conventions. Recreating those runs requires preparing the corresponding inputs. The maintained evaluator covers the paper's KV reader.

The strongest comparisons are the paired ones with a fixed budget and common prompts. A frozen target-blind reader, a guided search, a union of many lists and a causal intervention answer different questions. Keep the model, cohort, readout budget, supervision, ranking rule and evaluation stage attached to every reported result.
