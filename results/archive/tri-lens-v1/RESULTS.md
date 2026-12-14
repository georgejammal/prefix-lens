# Can prefix attention reveal an unspoken intermediate concept?

Each method independently produces up to 64 lists without knowing the target. The 100-projection cap applies to the entire inference procedure for each method. No additional vocabulary projections select heads. The 31- and 63-list results reuse the beginning of the frozen order. No row combines successes from separate methods.

We score a concept if any list ranks an accepted token in the top ten. We average concepts within prompts, prompts within tasks, and the five tasks with equal weight. The test prompts were excluded from fitting these readers but have been used repeatedly for exploratory analysis. The paired 95% intervals use 10,000 within-task prompt resamples. They do not account for choosing among several methods.

## OLMo 3 7B Instruct

227 prompts cover 286 targets. Changes are percentage points with paired 95% intervals.

| Method | 7 lists, % | 31 lists, % | 64 lists, % | Change vs J++ | Change vs 64-head mix |
|---|---:|---:|---:|---:|---:|
| J++ | 42.94 | 50.01 | — | — | — |
| Original head mix | 42.37 | 59.85 | 63.89 | +13.88 [+9.29, +19.10] | — |
| Original mix with MLP term | — | — | 64.22 | +14.21 [+9.38, +19.53] | +0.33 [-1.26, +2.06] |
| Contextual Residual | 38.45 | 59.02 | 65.98 | +15.97 [+11.30, +21.16] | +2.09 [+0.26, +4.14] |
| Binding alone | 4.08 | 5.07 | 6.58 | -43.43 [-48.45, -37.84] | -57.31 [-62.14, -51.86] |
| Residual Binding | 45.80 | 61.08 | 65.72 | +15.71 [+10.97, +21.04] | +1.83 [+0.33, +3.32] |
| Implicit Concept | 36.32 | 57.12 | 63.39 | +13.38 [+8.57, +18.61] | -0.50 [-3.40, +2.29] |

The 64 selected heads span 20 layers. The seven-list comparison uses the first seven selected heads from 6 layers and the standard seven equally spaced J++ layers. No reader was refitted for this cutoff. Changes compare the 64-list readers against all-layer J++ or the 64-head mix. The historical MLP result uses saved ranks on these same prompts.

### Recall@10 by task (%)

| Method | Multihop | Multilingual | Typo | Association | Poetry |
|---|---:|---:|---:|---:|---:|
| J++ (all layers) | 87.50 | 45.00 | 98.70 | 9.09 | 9.76 |
| Original head mix | 100.00 | 75.42 | 92.21 | 29.87 | 21.95 |
| Original mix with MLP term | 100.00 | 73.33 | 93.51 | 29.87 | 24.39 |
| Contextual Residual | 100.00 | 77.08 | 94.81 | 31.17 | 26.83 |
| Binding alone | 8.33 | 20.83 | 0.00 | 1.30 | 2.44 |
| Residual Binding | 100.00 | 84.58 | 90.91 | 31.17 | 21.95 |
| Implicit Concept | 100.00 | 72.92 | 90.91 | 31.17 | 21.95 |

### Unseen targets

The first check excludes targets with an accepted token ID in the visible prefix. The second also excludes target IDs or names used as calibration labels or decoys for any reader. These checks cannot rule out all other surface clues.

| Method | Absent from prefix (285 targets), % | Also unseen in calibration (239 targets), % |
|---|---:|---:|
| J++ (all layers) | 49.78 | 47.89 |
| Original head mix | 63.89 | 63.26 |
| Original mix with MLP term | 64.22 | 63.59 |
| Contextual Residual | 65.98 | 64.88 |
| Binding alone | 6.73 | 0.82 |
| Residual Binding | 65.72 | 62.66 |
| Implicit Concept | 63.39 | 62.69 |

### Arithmetic and matched controls

We take the best rank for each number across the same frozen lists. A win requires the correct number to rank in the top ten and at least as high as the alternative. Ranks 2 and 7, or 2 and 2, both count as wins. Ranks 11 and 11 do not. The tie count is included in the win total. The pair columns require a win in both directions. Parentheses give the number of those wins that involved a tie in at least one direction. The released Recall@10 column ignores the alternative. Comparisons use prompts where both numbers have accepted single-token forms.

| Method | Released Recall@10 | Top-ten wins | Of which both in top ten | Ties in top ten | Different answers, pair wins | Same answer, pair wins |
|---|---:|---:|---:|---:|---:|---:|
| J++ (all layers) | 43/55 | 38/55 | 20 | 1 | 9/40 (3) | 7/40 (1) |
| Original head mix | 50/55 | 38/55 | 21 | 3 | 13/40 (4) | 12/40 (5) |
| Contextual Residual | 48/55 | 41/55 | 23 | 6 | 11/40 (2) | 13/40 (3) |
| Binding alone | 20/55 | 17/55 | 8 | 3 | 5/40 (3) | 3/40 (0) |
| Residual Binding | 53/55 | 40/55 | 38 | 12 | 26/40 (23) | 16/40 (11) |
| Implicit Concept | 49/55 | 38/55 | 19 | 2 | 14/40 (3) | 14/40 (6) |

With the same 31 projections as J++, the released top-ten wins were J++ (all layers) 38/55, Original head mix 31/55, Contextual Residual 33/55, Binding alone 13/55, Residual Binding 39/55, Implicit Concept 31/55.

The same-answer arithmetic controls move parentheses while preserving the operands and correct result. Some models may exploit associativity without computing a particular intermediate. A separate geography check holds the continent fixed and varies the country. There are only four city pairs in two phrasings each.

| Geography | Both directions, ties included | Both in top ten, ties included |
|---|---:|---:|
| J++ (all layers) | 5/8 | 0/8 (0) |
| Original head mix | 8/8 | 8/8 (1) |
| Contextual Residual | 8/8 | 7/8 (0) |
| Binding alone | 0/8 | 0/8 (0) |
| Residual Binding | 8/8 | 8/8 (0) |
| Implicit Concept | 8/8 | 8/8 (0) |

### Checks

- The calibration split contained 54 benchmark prompts and 96 separate arithmetic prompts for Binding. Implicit Concept used 148 same-answer pairs. The prefix readers used the original development-selected heads.
- WikiText provided a mean for 3,119 of 3,826 visible earlier token occurrences. An unseen token keeps its original value.
- The smallest cosine similarity between reconstructed and observed attention outputs across general test prompts was 0.999994.

- J++ (all layers) had 136 best ranks that differed from the archived run. 0 targets changed top-ten hit status.
- Original head mix had 3 best ranks that differed from the archived run. 0 targets changed top-ten hit status.

[All scores](olmo/general.csv) · [Target ranks](olmo/target_ranks.csv) · [Controls](olmo/controls.csv) · [Control ranks](olmo/control_ranks.csv)

## Qwen3.6-27B

329 prompts cover 526 targets. Changes are percentage points with paired 95% intervals.

| Method | 7 lists, % | 63 lists, % | 64 lists, % | Change vs J++ | Change vs 64-head mix |
|---|---:|---:|---:|---:|---:|
| J++ | 59.53 | 71.98 | — | — | — |
| Original head mix | 60.34 | 78.62 | 78.62 | +6.64 [+2.86, +10.52] | — |
| Original mix with MLP term | — | — | 77.48 | +5.50 [+1.96, +9.12] | -1.14 [-4.30, +1.98] |
| Contextual Residual | 58.60 | 76.47 | 76.47 | +4.49 [+1.08, +7.98] | -2.15 [-5.33, +1.02] |
| Residual Binding | 58.20 | 78.65 | 78.65 | +6.66 [+2.81, +10.57] | +0.02 [-2.47, +2.55] |
| Implicit Concept | 58.44 | 77.18 | 77.18 | +5.20 [+1.61, +8.88] | -1.44 [-3.95, +1.09] |

The 64 selected heads span 13 layers. The seven-list comparison uses the first seven selected heads from 6 layers and the standard seven equally spaced J++ layers. No reader was refitted for this cutoff. Changes compare the 64-list readers against all-layer J++ or the 64-head mix. The historical MLP result uses saved ranks on these same prompts.

### Recall@10 by task (%)

| Method | Multihop | Multilingual | Typo | Association | Poetry |
|---|---:|---:|---:|---:|---:|
| J++ (all layers) | 95.00 | 82.69 | 98.70 | 51.22 | 32.31 |
| Original head mix | 95.00 | 89.23 | 97.40 | 56.10 | 55.38 |
| Original mix with MLP term | 90.00 | 90.77 | 96.10 | 59.76 | 50.77 |
| Contextual Residual | 97.50 | 89.23 | 97.40 | 59.76 | 38.46 |
| Residual Binding | 97.50 | 97.69 | 96.10 | 57.32 | 44.62 |
| Implicit Concept | 97.50 | 87.31 | 96.10 | 57.32 | 47.69 |

### Unseen targets

The first check excludes targets with an accepted token ID in the visible prefix. The second also excludes target IDs or names used as calibration labels or decoys for any reader. These checks cannot rule out all other surface clues.

| Method | Absent from prefix (522 targets), % | Also unseen in calibration (293 targets), % |
|---|---:|---:|
| J++ (all layers) | 71.93 | 72.86 |
| Original head mix | 78.57 | 81.52 |
| Original mix with MLP term | 77.40 | 77.84 |
| Contextual Residual | 76.43 | 78.95 |
| Residual Binding | 78.63 | 78.75 |
| Implicit Concept | 77.15 | 79.34 |

### Arithmetic and matched controls

We take the best rank for each number across the same frozen lists. A win requires the correct number to rank in the top ten and at least as high as the alternative. Ranks 2 and 7, or 2 and 2, both count as wins. Ranks 11 and 11 do not. The tie count is included in the win total. The pair columns require a win in both directions. Parentheses give the number of those wins that involved a tie in at least one direction. The released Recall@10 column ignores the alternative. Comparisons use prompts where both numbers have accepted single-token forms.

| Method | Released Recall@10 | Top-ten wins | Of which both in top ten | Ties in top ten | Different answers, pair wins | Same answer, pair wins |
|---|---:|---:|---:|---:|---:|---:|
| J++ (all layers) | 45/54 | 35/52 | 23 | 4 | 7/17 (2) | 4/13 (0) |
| Original head mix | 48/54 | 34/52 | 24 | 10 | 6/17 (3) | 2/13 (1) |
| Contextual Residual | 45/54 | 31/52 | 24 | 9 | 4/17 (2) | 2/13 (2) |
| Residual Binding | 53/54 | 37/52 | 35 | 19 | 10/17 (6) | 6/13 (5) |
| Implicit Concept | 48/54 | 36/52 | 29 | 13 | 11/17 (7) | 5/13 (3) |

With the same 63 projections as J++, the released top-ten wins were J++ (all layers) 35/52, Original head mix 34/52, Contextual Residual 31/52, Residual Binding 37/52, Implicit Concept 36/52.

Qwen splits multidigit numbers into digits. We kept only whole single-token forms accepted by the J++ arithmetic synonym table. For paired tests we retained complete pairs with scoreable, invisible targets and alternatives in both prompts. The denominators differ from OLMo.

The same-answer arithmetic controls move parentheses while preserving the operands and correct result. Some models may exploit associativity without computing a particular intermediate. A separate geography check holds the continent fixed and varies the country. There are only four city pairs in two phrasings each.

| Geography | Both directions, ties included | Both in top ten, ties included |
|---|---:|---:|
| J++ (all layers) | 8/8 | 8/8 (0) |
| Original head mix | 8/8 | 8/8 (0) |
| Contextual Residual | 8/8 | 8/8 (0) |
| Residual Binding | 8/8 | 8/8 (0) |
| Implicit Concept | 8/8 | 8/8 (0) |

### Checks

- The calibration split contained 80 benchmark prompts and 40 separate arithmetic prompts for Binding. Implicit Concept used 79 same-answer pairs. The prefix readers used the original development-selected heads.
- WikiText provided a mean for 3,744 of 4,999 visible earlier token occurrences. An unseen token keeps its original value.
- The smallest cosine similarity between reconstructed and observed attention outputs across general test prompts was 0.999980.

- J++ (all layers) had 105 best ranks that differed from the archived run. 0 targets changed top-ten hit status.
- Original head mix had 79 best ranks that differed from the archived run. 4 targets changed top-ten hit status.

[All scores](qwen/general.csv) · [Target ranks](qwen/target_ranks.csv) · [Controls](qwen/controls.csv) · [Control ranks](qwen/control_ranks.csv)

## How to interpret the comparison

The transfer rule was specified before OLMo scoring. We advanced each new 64-list reader with a gain of at least ten points over all-layer J++ and a positive lower bound on its paired interval. The previous head mix already cleared that bar on OLMo. Its comparison with each new reader isolates the additional benefit.

The controls test whether a reader distinguishes nearby alternatives. A successful readout alone does not establish that the model used that intermediate to produce its final answer.

[Algorithms and evaluation protocol](../../../versions/tri-lens-v1/README.md)
