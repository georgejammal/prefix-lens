# Prefix Lens

**Prefix Lens** searches for a target concept across token positions and layers by combining J++ readouts from multiple hidden states. On the five J++ readout tasks, searching the visible prefix with seven frozen J++ layers raises macro Recall@10 from **59.28% to 93.85% on Qwen3.6-27B** and from **42.94% to 89.03% on OLMo-3-7B-Instruct**. The search uses the supplied target to rank candidate readouts. These scores measure whether an accepted token appears in the top ten of **any** tested readout. They do not measure blind concept discovery or causal influence.

![Grouped bars compare Qwen and OLMo for current-state J++, current-token mixtures, four-token look-back and full-prefix search.](figures/figure1.png)

**Figure 1.** Each pair shows independently evaluated scores on the same model-specific cohort. Error bars are 95% percentile intervals from 10,000 prompt bootstrap samples stratified by task. All targets of a prompt stay together. The colors identify models throughout. The bar styling follows [J++ Figure 1a](https://www.lesswrong.com/posts/nc9dHfcB22JdMzGbr/j-lens-jacobian-filtering-enables-more-faithful-workspace). [Figure values](figures/figure1.csv)

## What each search component adds

| Seven-layer readout | Qwen Recall@10 | Gain (pp) | OLMo Recall@10 | Gain (pp) |
|---|---:|---:|---:|---:|
| J++ at the current token, best of seven individual layers | 59.28% | — | 42.94% | — |
| Current token only, including mixtures across layers | 63.97% | +4.68 | 49.05% | +6.11 |
| Best single state at any visible token | 75.63% | +16.35 | 69.00% | +26.06 |
| Current + previous four tokens, with mixtures | 79.94% | +20.65 | 73.01% | +30.07 |
| **Prefix Lens** (full visible prefix) | **93.85%** | **+34.57** | **89.03%** | **+46.08** |

Gains use the unrounded current-token baseline. The current-only, four-token and unrestricted searches each used their own beam and allow up to six states. Each row includes its eligible single-state readouts. The current-only mixture row is a separate experiment: full-prefix mixtures have exactly one state at the current token.

### How far back does useful evidence appear?

A lag of one means the immediately preceding token. The **pairs** columns exhaustively compare every current-to-earlier pair within the window, plus the current-token baseline. The **up to six** columns restrict the candidates actually scored by the full-prefix search: every contributor must fall inside the window, and eligible single states count. This measures sensitivity to discarding distant candidates. A fresh beam optimized for a short window can find different larger mixtures, as the independently searched four-token row above illustrates.

| Maximum look-back | Qwen pairs | Qwen up to six | OLMo pairs | OLMo up to six |
|---|---:|---:|---:|---:|
| Current token alone (baseline) | 59.28% | 59.28% | 42.94% | 42.94% |
| 1 token | 68.35% | 68.59% | 53.04% | 55.72% |
| 2 tokens | 71.92% | 72.78% | 58.78% | 61.54% |
| 4 tokens | 75.86% | 78.31% | 62.86% | 67.60% |
| 8 tokens | 78.09% | 84.17% | 69.04% | 77.03% |
| 16 tokens | 80.00% | 88.64% | 71.32% | 84.35% |
| Full visible prefix | 81.10% | 93.85% | 72.10% | 89.03% |

### Earlier tokens at the same layer versus different layers

| Allowed depths in each mixture | Qwen pairs | OLMo pairs | Qwen up to six | OLMo up to six |
|---|---:|---:|---:|---:|
| Same layer at current and earlier positions | 76.45% | 63.49% | 78.73% | 71.78% |
| At least two different layers | 81.10% | 70.60% | 93.85% | 89.03% |
| Either | 81.10% | 72.10% | 93.85% | 89.03% |

Same-layer pairs alone improve over current-token J++ by **17.16 pp on Qwen** and **20.54 pp on OLMo**. For pairs, both comparisons include the same seven current singletons and enumerate all eligible pairs. At each earlier position there are seven same-layer pairs and 42 cross-layer pairs, so the candidate budgets differ. For larger mixtures, we filter the already searched prefix beam by depth pattern and retain the same prefix-singleton baseline in both rows. Those larger-mixture columns describe what the winning search visited; they do not estimate the performance of a separately optimized same-layer-only beam.

## Algorithm

1. Select seven layers at evenly spaced intervals across the model’s depth. At each visible token, capture the output of each selected layer. The current position is the benchmark's designated readout token.
2. For each state, use its layer's frozen J++ map to transport it to the final representation. RMS-normalize the transported vector, apply the model's final norm gain and vocabulary head, and mask excluded tokens (same as J++). Cache that score vector once per state.
3. Rank the supplied target at every single state. If the search continues, score every pair with one current state and one earlier state. Sum the cached vocabulary scores with equal coefficients. A mean gives the same mathematical ranking. The implementation sums in FP32.
4. For each target, keep up to four best-ranked parent tuples with distinct top-ten vocabulary sets. Extend each parent by one unused earlier state, deduplicate and repeat through six states. An earlier token may contribute multiple layers. Equal vocabulary scores favor smaller token IDs.
5. In prefix-only mode, finish each round and stop as soon as the target reaches rank 1. The first minimum in candidate order wins within a round. Ties across rounds favor fewer states, so a larger mixture cannot replace a rank-1 winner. Each target stops independently.

For one winning readout per target, run `python readout.py qwen --prefix-only --output winners` or substitute `olmo`. Each prompt's JSON records the winning rank, zero-based (token position, layer) pairs, equal weights and number of readouts scored. Add `--no-early-stop` for a full six-round comparison. The reproduction commands below collect all rounds for the ablation tables.

### Rank-1 stopping latency

The benchmark timed one target at a time on an NVIDIA RTX A5000. Each pair used the same saved hidden states and GPU, with four repetitions per version after warmup and alternating execution order. Times below are milliseconds per query, averaged across repetitions before computing the mean and median over targets. The first two columns of timings include projecting the seven layers and building the score cache. The last two start with the cache ready. Model inference and file I/O are outside the timer.

| Model | Mean, full → early | Median, full → early | Cached mean, full → early | Cached median, full → early |
|---|---:|---:|---:|---:|
| Qwen3.6-27B | 32.32 → 25.62 | 22.86 → 20.03 | 9.30 → 3.02 | 7.25 → 0.54 |
| OLMo-3-7B-Instruct | 16.51 → 12.27 | 14.44 → 9.66 | 7.71 → 3.50 | 7.21 → 1.49 |

Early stopping skipped at least one round for 434 of 526 Qwen targets and 207 of 286 OLMo targets. Both versions selected identical ranks, positions, layers and weights for all 812 queries. The ranks and positions also matched the original candidate archives.

## Benchmark and reproduction

The evaluation uses five tasks: multihop, multilingual, typo, association and poetry. Qwen contributes **329 prompts / 526 targets**; OLMo contributes **227 prompts / 286 targets** after model-specific selection. For each target, any accepted token form can score a hit. We average hits within each prompt, then prompts within each task, then the five tasks equally. The figure compares methods within each model's frozen cohort. Earlier visible tokens are eligible even when they literally match a target; the headline scores include those cases.

| Task | Qwen prompts | Qwen J++ | Qwen Prefix Lens | OLMo prompts | OLMo J++ | OLMo Prefix Lens |
|---|---:|---:|---:|---:|---:|---:|
| multihop | 40 | 72.50% | 100.00% | 12 | 79.17% | 100.00% |
| multilingual | 65 | 76.15% | 95.38% | 20 | 30.83% | 88.33% |
| typo | 77 | 96.10% | 98.70% | 77 | 92.21% | 100.00% |
| association | 82 | 37.80% | 89.02% | 77 | 5.19% | 71.43% |
| poetry | 65 | 13.85% | 86.15% | 41 | 7.32% | 85.37% |

[Per-target ranks](results/target-ranks.csv) support all three tables and the figure. [Benchmark manifests](benchmark/) fix the visible token IDs, accepted target IDs and vocabulary masks. [Upstream J++ files and attribution](third_party/jpp_lens/README.md) are kept separately from our evaluator.

To regenerate the figure from the included results on a CPU:

```sh
python -m pip install numpy pandas matplotlib
python figure.py
```

To run the search with model weights, use Python 3.12 and a Linux CUDA environment with sufficient GPU and host memory for the model, FP32 lens maps and vocabulary-score cache. Install the CUDA build of PyTorch 2.11 with its matching Triton package, then run:

```sh
python -m pip install -r requirements.txt
python readout.py qwen --output candidates
python readout.py olmo --output candidates
python ablations.py candidates results/replayed-ranks.csv
python figure.py --ranks results/replayed-ranks.csv --output figures/replayed
```

Use `--item 0` for one manifest entry. [readout.py](readout.py) loads the pinned weights on demand and [search.py](search.py) implements the search and beam tie-breaking. The archived experiment combined batched prefix captures with previously saved current-token activations. The default command recaptures activations from the exact saved input IDs; different capture batching or hardware can affect close ranks. If the original frozen capture bank is available, pass `--captures PATH` to replay those activations. The included scores and confidence intervals are computed from the original candidate archives.
