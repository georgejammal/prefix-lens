# Three readers over prefix attention

[Research summary](../../README.md) · [Results with paired intervals](../../results/archive/tri-lens-v1/RESULTS.md) · [Head selection](../concept-routing-v1/) · [Earlier arithmetic fit](../arith-route-v1/)

The experimental unit here is **one selected attention head**. Each reader emits one vector per head. A fixed bank of 64 heads spans 20 layers on OLMo and 13 on Qwen. The first seven heads come from six layers on each model. The 7 and 31 or 63 projection measurements truncate the same order. Each reader gets its own evaluation. We never take a union of different readers for these scores.

## Inputs and indexing

[OLMo collection](collect_olmo.py) and [Qwen collection](collect_qwen.py) extract features from a frozen model. The heads were selected on development examples by the earlier [routing study](../../results/archive/concept-routing-v1/). That selection used the marginal MLP term. The readers below reuse the bank without rerunning this MLP intervention. The [fixed head lists](../../results/archive/concept-routing-v1/fixed-mix-heads.csv) identify the sources.

1. At readout position `t` in block `j`, obtain each selected head's current query and its cached keys and values. Include the current token in the softmax denominator. Use the model's scale, position encoding, masks and mapping from query to KV heads.
2. Keep only earlier positions in the weighted value sum. Project this head through its own columns of the attention output matrix. Qwen applies the current query's gate. OLMo uses the scaling of the full attention output. Renormalizing only the isolated head would change its contribution.
3. Map this vector and the current block output through the frozen map for block `j`. RMS-normalize the two transported vectors separately. Call them `c` and `h`. The raw contribution and the current state have different origins even when the map is shared.
4. Construct one vector per head, apply the frozen final norm and vocabulary projection, mask excluded forms and score each list independently. The reader never sees the held-out target during vector construction.

```text
current     [batch, eligible layers, width]    one transported state per block
heads       [batch, 64, width]                 one transported contribution per head
layer       [64]                               block index associated with each head
h           current[:, layer, :]               repeat a block when several heads share it
c           heads
base        (h + c) / 2
```

## What differs across readers

| Arm | Implementation | One decoded vector per selected head | Additional fit |
|---|---|---|---|
| `base` | [head_mix](contextual.py) | `(h + c) / 2` | Previously selected head bank |
| `context` | [contextual_residual](contextual.py) | `(h + c_centered) / 2` | Token-conditioned value means from WikiText |
| `binding` | [Binding](binding.py) | `U((P h) ⊙ (Q c))` | Shared rank-96 factors |
| `binding_skip` | [Binding with skip](binding.py) | `base + U((P h) ⊙ (Q c))` | Independently fitted rank-96 factors |
| `implicit` | [Implicit](implicit.py) | `base + W @ concat(current, heads)` | A mixing matrix fitted on contrast pairs |

**Contextual Residual.** Estimate a value vector for each observed token ID and selected head over 1,000 WikiText passages truncated to 128 tokens. Subtract that mean from each earlier value before attention pooling. Unseen token IDs keep their original values. Coverage was 3,119 of 3,826 earlier occurrences on OLMo and 3,744 of 4,999 on Qwen. This subtracts a token's typical contribution before transport and RMS normalization.

**Binding.** For width `d` and rank `r = 96`, two bias-free matrices project to `r` coordinates. Multiply matching coordinates and lift the product back to width `d`. The three matrices contain `3rd` parameters shared by all heads. In the residual arm, the last matrix starts at zero so the initial reader equals the base mix. The standalone version performed poorly on OLMo and did not advance to Qwen.

**Implicit Concept.** A zero-initialized matrix of shape `[64, L + 64]` combines the `L` current block outputs and the 64 contributions. Training uses pairs with a common final answer and opposite intermediate labels. Each prompt is read independently at inference. Using the same final answer helps distinguish cues to that answer from cues to the intermediate.

## Supervision and scoring

[learners.py](learners.py) and [fit_readers.py](fit_readers.py) implement fitting. Base checkpoints, J++ maps, head order, vocabulary matrix and final normalization stay frozen.

| Calibration data | OLMo | Qwen |
|---|---:|---:|
| General development prompts for Binding | 54 | 80 |
| Additional arithmetic expressions for Binding | 96 | 40 |
| Same-answer training pairs for Implicit Concept | 148 | 79 |

Calibration uses the correct vocabulary rows and either an explicit foil or a same-task negative centroid. The objective rewards a positive margin over the alternative, averaging the strongest eight heads and also including the full bank. An alignment penalty discourages large departures from the original mixtures. Implicit Concept adds a paired margin term so the same heads can prefer opposite intermediates across paired prompts.

The archived fits used 12 epochs of AdamW, batches of 32 contrast examples, weight decay 0.01, gradient clipping at 1 and seed 20261214. Learning rates were 0.00015 for Binding and 0.002 for Implicit Concept. See the [OLMo](../../results/archive/tri-lens-v1/olmo/fit.json) and [Qwen](../../results/archive/tri-lens-v1/qwen/fit.json) fit records for loss histories. These JSON files contain metadata and losses. Reconstructing the learned weights requires the corresponding feature inputs.

## Evaluation decisions

- [matched.py](matched.py) and [same.json](same.json) define the paired cases. [qcohort.py](qcohort.py) enforces scoreable whole-token forms on Qwen. A missing alternative excludes a case from the head-to-head comparison.
- [report_lenses.py](report_lenses.py) checks cohorts, readout counts and source identities. [summary.py](summary.py) and [verify_scores.py](verify_scores.py) support the original reporting workflow. The portable [CSV checker](../../results/check_archive.py) uses only Python's standard library.
- OLMo was evaluated first. A method advanced if its 64-list gain over all-layer J++ reached ten percentage points with a positive lower endpoint of its paired 95% interval. The [saved decision](olmo_gate.json) lists the three qualifying new methods. The base mix already passed that threshold, so improvements over the base mix are the informative comparison.
- The general test prompts were excluded from fitting but examined repeatedly across studies. Arithmetic wins require a correct rank of at most ten and no worse than the foil. We adopted this tie-inclusive rule after seeing OLMo results. The CSV files also preserve strict wins. For paired controls both directions must qualify.

## Reuse

The individual reader modules can be inspected independently. Feature extraction and reporting additionally depend on [shared utilities](../context-components-v1/), [routing](../concept-routing-v1/), [live attention](../live-kv-v1/), [the model adapter](../../third_party/jpp_lens/) and historical input caches. The Qwen collector checks the earlier OLMo decision. The original signatures refer to the collection-time source and features. See the [archive conventions](../README.md#how-to-read-the-code) before adapting collectors to a new workspace.
