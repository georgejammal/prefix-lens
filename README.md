# Prefix Lens

**Can attention to earlier tokens reveal an unspoken concept at the same vocabulary projection budget as all-layer J++?**

Prefix Lens uses **Residual Binding** to combine a current hidden state with information that an attention head reads from earlier tokens. The reader uses a fixed set of heads and receives no target at inference. On the five-task benchmark, it improved macro Recall@10 by **11.07 percentage points on OLMo** and **6.66 points on Qwen**.

[Implementation](versions/residual_binding/reader.py) · [Fitted weights](weights/) · [Evaluation](evaluate.py) · [Per-task scores](results/recall.csv) · [Arithmetic and controls](results/controls.csv)

![All-layer J++ and Prefix Lens at equal budgets. OLMo scores 50.01% and 61.08% at 31 projections. Qwen scores 71.98% and 78.65% at 63 projections.](results/recall.svg)

| Model | Projections per method | All-layer J++ | Prefix Lens | Gain in points | Paired 95% interval on gain |
|---|---:|---:|---:|---:|---:|
| OLMo 3 7B Instruct | 31 | 50.01% | **61.08%** | +11.07 | +6.32 to +16.32 |
| Qwen3.6-27B | 63 | 71.98% | **78.65%** | +6.66 | +2.81 to +10.57 |

Gains use unrounded scores. We selected this reader after examining multiple approaches on these evaluation prompts. The results are exploratory. A readout hit shows that the concept is recoverable. Demonstrating that it caused the model's answer requires a separate intervention.

## Which country did what?

[Read the 12-page study](results/roles/Role-Attention.pdf) · [Inspect all 15 figures](results/roles/figures) · [Run the analysis](experiments/README.md) · [Download the recorded measurements](https://github.com/georgejammal/prefix-lens/tree/a96df873e793d34155b909cd172a73faedd2a19d/records)

Two delegations come from São Paulo and Guadalajara. The first hosts the second. The model can associate the cities with Brazil and Mexico. Does it also track which country is hosting? We tested where attention moves when we change the event or ask about the other participant.

![Qwen layer 39 head 2 redirects attention between two cities when we reverse the host or change the question.](results/roles/figures/00-qwen-example.png)

**The question matters.** The Qwen head shown above attends more to the actor's city on 220 of 528 events before either question. Once asked for the actor, it does so on 524. That second number measures retrieval after an explicit request.

### Before either question

A trigram classifier solved the first active/passive test perfectly. We therefore kept the cities and grammatical subject fixed and replaced *lent to* with *borrowed from*, or *sent to* with *received from*. The source changes. Each model saw 528 events forming 264 matched reversals. Neither country name appears in the input.

| Source city accuracy | OLMo 3 7B | Qwen3.6 27B | Gemma 4 31B |
|---|---:|---:|---:|
| J++ country scores | 45.1% | 52.1% | 46.6% |
| Prefix country scores | 51.5% | 57.2% | 43.2% |
| Relative city attention | **56.3%** | **70.3%** | **58.9%** |
| Text trigrams | 50.0% | 50.0% | 50.0% |

These are **supervised role diagnostics**. The first three rows use equally many scalar features within each model and the same ridge classifier fitted on 224 separate development events. The attention probe uses annotated city spans. The vocabulary probes use the two candidate country logits in city order. The comparison does not measure unconstrained generation or Recall@10.

![Each point compares opposite versions of one event. The purple points are correct in both directions.](results/roles/figures/12-verb-reversals.png)

On Qwen, attention shifted toward the correct city on **264 of 264** reversals. It chose the correct city in both versions on **107 of 264**. The corresponding counts were 187 and 40 for Prefix scores, and 160 and 25 for J++ scores. [Counts by verb](results/roles/tables/reversal-counts.csv) show why the direction of a change and the accuracy of the decision should be reported separately.

### Two stronger tests

- **Hide the country–city mapping.** Present two alphabetized countries. Fit one readout to match countries to city positions and another to assign roles. On Qwen the combination gets 59.3% of events right versus 55.5% for direct country scores. The paired gain interval spans zero. Strict accuracy across both directions is 30.7% versus 13.6%. [Country assignment](experiments/roles/binding.py) · [Results with intervals](results/roles/tables/binding.csv)
- **Intervene on attention.** On OLMo, changing how eight heads divide attention between the cities reversed 42 of 706 initially correct country preferences, versus one for a layer-matched random set. The two preferences reversed together in zero of the 186 events where both were initially correct. The evidence supports a partial effect on the answer. [Edit rule](experiments/roles/causal.py) · [Controls](results/roles/tables/olmo-intervention.csv)

### Other completed experiments

| Study | What was measured | Evidence |
|---|---|---|
| Expanded readout | 791 additional geographic, association and multilingual prompts with scoreable subsets | [Inputs and provenance](experiments/implicit/DATA.md) · [Task results](results/implicit-report/readouts.csv) |
| Implicit sentences | Recover two participants and an action, including new wording, passive voice and vocabulary restrictions | [Three-model report](results/implicit-report/REPORT.md) · [Country results](results/implicit-report/countries.csv) |
| Intervention and controls | Intermediate swaps on 90 original and 432 additional inputs, arithmetic foils, and focus versus avoid prompts | [Swaps](results/implicit-report/swaps.csv) · [Arithmetic](results/implicit-report/arithmetic.csv) · [Suppression](results/implicit-report/suppression.csv) |
| Prompt formatting | Compare the original completion with removal of one trailing ASCII space | [Decoder audit](results/format-audit-v1/REPORT.md) · [Paired scores](results/format-audit-v1/sensitivity.csv) |

**Five-task rerun after trimming.** The correctness filter changes with the prompt ending. These native BF16 results use newly eligible prompts and the same number of lists for both methods. They are separate from the original release above.

| Model | Eligible prompts | Lists | All-layer J++ | Prefix Lens | Gain in points |
|---|---:|---:|---:|---:|---:|
| OLMo 3 7B Instruct | 248 | 31 | 44.72% | 56.43% | +11.71 |
| Qwen3.6 27B | 345 | 63 | 68.70% | 76.06% | +7.36 |
| Gemma 4 31B | 355 | 59 | 59.97% | 73.65% | +13.68 |

The original Gemma filter left no held-out poems. Its original macro therefore spans four tasks. The trimmed run covers five. The [fixed-cohort audit](results/format-audit-v1/sensitivity.csv) also compares the two prompt endings without changing the evaluation set.


## What the budget matches

One vocabulary projection maps one vector to a ranked list of vocabulary tokens. A batched call that decodes 31 vectors counts as 31 projections.

- **All-layer J++** decodes the current state once at every block with a fitted map. The last block has no intermediate map.
- **Prefix Lens** decodes one vector per selected attention head. The fixed list has exactly as many entries as there are intermediate maps. The [31 OLMo heads](benchmark/olmo/heads.json) span 19 blocks. The [63 Qwen heads](benchmark/qwen/heads.json) span 13 full-attention blocks. Several heads can come from the same block.
- **Both methods** are graded on the same prompts, accepted tokens, masks and number of lists within each model. The head order is fixed before evaluation. Selecting a head at inference requires no vocabulary projection.

The saved comparison uses the first 31 or 63 outputs of a larger frozen bank. The code here constructs only the selected outputs at inference. This matches the number of opportunities to recover a target. Training, feature extraction and elapsed time can still differ. The tables report archived rankings, so individual ranks may change with hardware, batching or BF16 rounding.

## How Residual Binding works

Consider the prompt “The language spoken in the country where São Paulo is located is …”. The model may answer *Portuguese* without writing *Brazil*. At the final position we want to recover the intermediate concept *Brazil* without supplying it to the reader.

### 1. Isolate what a head reads from the prefix

At current token `t` and block `j`, the selected head's current query scores every visible key. Attention weights include the current key in the softmax denominator. Only the earlier values enter the sum.

```text
attention = softmax(scaled scores of the current query against all visible keys)
past      = sum(attention[p] × value[p] for p < t)
write     = project past through this head's columns of the attention output matrix
```

Qwen applies the current query's sigmoid gate before the output projection. OLMo uses the gain and RMS divisor of the full attention output. The implementation also reconstructs the complete attention output and checks agreement with the native computation before using the isolated writes.

The keys and values can come from the existing KV cache. There is no need to retain earlier residual streams. The current query and attention normalization are still needed.

### 2. Put both sources in the same space

Apply the frozen J++ map for block `j` separately to the current block output and the head's earlier-token contribution. RMS-normalize the two transported vectors independently.

```text
h = RMS_normalize(J[j] @ current_block_output)
c = RMS_normalize(J[j] @ write)
```

The two sources come from the same block. The block output represents the model's current computation. The isolated write represents what one head brought forward from earlier positions. Applying a map fitted on block outputs to an isolated write is an approximation.

### 3. Bind the two representations and decode once

$$
z = (h+c)/2 + U\big((P h) \odot (Q c)\big).
$$

The first term retains both sources. The learned matrices `P` and `Q` each project to 96 coordinates. Multiplying corresponding coordinates lets a feature in the current state modulate a feature from the prefix. The matrix `U` maps this interaction back to the residual width. All selected heads in one model share these three matrices.

Apply the model's final norm and vocabulary head to each resulting vector, then mask excluded tokens. The reader emits exactly one list per selected head for the entire prompt. The grader can check multiple targets against those same lists.

## Fitting and checkpoints

The model, J++ maps, vocabulary head and head order stay frozen. The head order was chosen greedily on development examples to cover still-missed intermediate concepts with equal task weighting. Selection used a marginal MLP response during development. The deployed reader does not rerun the MLP.

| Model | Width | Fitted parameters | General calibration prompts | Arithmetic calibration prompts | Download |
|---|---:|---:|---:|---:|---|
| OLMo | 4,096 | 1,179,648 | 54 | 96 | [OLMo weights](weights/olmo.safetensors) |
| Qwen | 5,120 | 1,474,560 | 80 | 40 | [Qwen weights](weights/qwen.safetensors) |

The [fitting objective](versions/residual_binding/fitting.py) rewards a correct concept's margin over an explicit arithmetic alternative or over a same-task negative centroid. It emphasizes the eight highest margins per example, includes a term for the mean margin and penalizes drift from the average of the two source vectors. The output matrix starts at zero. The original fit used 12 epochs of AdamW with a learning rate of 0.00015.

The calibration manifests preserve the complete head bank used to learn the shared matrices. The additional calibration heads only supply training features. At evaluation the [loader](prefix_lens.py) reads the model's fixed inference order from `heads.json`. It never consults calibration labels to choose a prediction.

## Five-task benchmark

The [benchmark inputs](benchmark/) preserve the visible token IDs, acceptable forms and masks for each model. The original release contains 496 prompts. Model correctness and single-token scoreability determine the available cohorts. The last five columns count evaluation prompts.

| Model | Prompts | Intermediate targets | Multihop | Multilingual | Typo | Association | Poetry |
|---|---:|---:|---:|---:|---:|---:|---:|
| OLMo | 227 | 286 | 12 | 20 | 77 | 77 | 41 |
| Qwen | 329 | 526 | 40 | 65 | 77 | 82 | 65 |

A target hits if any accepted form reaches rank ten or better on any list. Rank is one plus the count of strictly higher scores. We average binary hits over targets within each prompt, then prompts within each task, then the five task means equally. Bootstrap intervals resample prompts within each task 10,000 times using paired outcomes. They describe the reported comparison without correcting for method selection.

### Recall@10 by task (%)

| Model and method | Multihop | Multilingual | Typo | Association | Poetry |
|---|---:|---:|---:|---:|---:|
| OLMo · J++ | 87.50 | 45.00 | **98.70** | 9.09 | 9.76 |
| OLMo · Prefix Lens | **100.00** | **72.92** | 88.31 | **24.68** | **19.51** |
| Qwen · J++ | 95.00 | 82.69 | **98.70** | 51.22 | 32.31 |
| Qwen · Prefix Lens | **97.50** | **97.69** | 96.10 | **57.32** | **44.62** |

Multilingual prompts show the largest gain on both models. Typo is the one task where both scores fall. The OLMo multilingual and multihop estimates are particularly sensitive to individual prompts because their cohorts are small.

### Does the gain survive removing visible targets?

First exclude targets whose accepted token IDs occur in the visible prefix. Then also exclude IDs or names seen as calibration labels or alternatives. The original filtering flags are preserved in the [OLMo ranks](results/olmo/target_ranks.csv) and [Qwen ranks](results/qwen/target_ranks.csv).

| Model | Subset | Targets | J++ | Prefix Lens |
|---|---|---:|---:|---:|
| OLMo | Absent from prefix | 285 | 49.78% | **61.08%** |
| OLMo | Also unseen in calibration | 239 | 47.89% | **57.47%** |
| Qwen | Absent from prefix | 522 | 71.93% | **78.63%** |
| Qwen | Also unseen in calibration | 293 | 72.86% | **78.75%** |

The gain persists under both exclusions. Other surface cues may still be available.

## Arithmetic and competing intermediates

For `(2 + 3) × 4` the correct intermediate is **5**. The competing calculation `3 × 4` yields **12**. A reader can surface both. We take each number's best accepted rank across the same lists. The two minima may come from different lists.

- **Recall** requires a correct rank of ten or better.
- **Win** also requires the correct rank to be at least as good as the alternative's. Ranks (2, 7) and (2, 2) win. Ranks (8, 3) and (11, 11) lose.
- **Strict win** requires the correct number to rank above the alternative. We adopted the tie-inclusive rule after inspecting OLMo results, so both counts are shown.

| Model and method | Recall | Wins including ties | Tied wins | Strict wins |
|---|---:|---:|---:|---:|
| OLMo · J++ | 43/55 | 38/55 | 1 | **37/55** |
| OLMo · Prefix Lens | **50/55** | **39/55** | 10 | 29/55 |
| Qwen · J++ | 45/54 | 35/52 | 4 | **31/52** |
| Qwen · Prefix Lens | **53/54** | **37/52** | 19 | 18/52 |

Prefix Lens recovers more correct numbers but also produces more ties. J++ wins more strict comparisons on both models. The [released set](third_party/jpp_lens/data/jlens/evaluations/lens-eval-order-ops.json) has 55 prompts. Qwen has 54 scoreable targets and 52 scoreable alternatives because the grader requires accepted whole-token forms.

### Paired controls

Reverse the required intermediate across two prompts. A pair succeeds if the reader wins in both directions. The same-answer arithmetic control holds the final answer fixed. Each cell gives paired wins including ties, with strict paired wins in parentheses.

| Model and method | Different final answers | Same final answer | Geography |
|---|---:|---:|---:|
| OLMo · J++ | 9/40 (6) | 7/40 (6) | 0/8 (0) |
| OLMo · Prefix Lens | 22/40 (5) | 12/40 (3) | 8/8 (8) |
| Qwen · J++ | 7/17 (5) | 4/13 (4) | 8/8 (8) |
| Qwen · Prefix Lens | 10/17 (6) | 6/13 (1) | 8/8 (8) |

The geography control uses four city pairs in two phrasings each. See [all control counts](results/controls.csv) and the individual [OLMo](results/olmo/control_ranks.csv) and [Qwen](results/qwen/control_ranks.csv) records.

## Reproduction

### Replay the Slurm measurements on CPU

Use Python 3.12 in a clean environment. The [experiment guide](experiments/README.md) covers individual studies, offline replay, the raw data commit and fresh Slurm collection. The following commands rebuild all three studies from the published measurements.

```sh
python -m pip install -r experiments/roles/requirements.txt
python experiments/replay.py all
```

### Verify the original saved results offline

The checks read the committed tables, manifests and weight files. They require only Python 3.12 and its standard library.

```bash
python -m unittest -v test_prefix_lens
```

### Evaluate the fitted reader

Use a BF16-capable CUDA environment. [The loader](prefix_lens.py) downloads the pinned model and [upstream J++ maps](third_party/jpp_lens/) on demand. The loader supports Qwen placement across two, three or four visible GPUs. The evaluation program runs Residual Binding only. The J++ numbers above are from the matched saved evaluation.

```bash
python -m pip install -r requirements.txt
python evaluate.py olmo --output runs/olmo.json
python evaluate.py qwen --output runs/qwen.json
python evaluate.py olmo --split official --output runs/olmo-arithmetic.json
python evaluate.py qwen --split official --output runs/qwen-arithmetic.json
```

`test` is the default five-task split. `official` uses the released arithmetic prompts. `contrast` and `same_test` use the paired controls. The projection count is fixed by the model.

### Optional refit

The published weights are ready to use. To fit the same reader from the supplied calibration prompts, write a new checkpoint to a separate path.

```bash
python fit.py olmo --output runs/olmo.safetensors
python evaluate.py olmo --checkpoint runs/olmo.safetensors
```

Use `qwen` for the other model. The [training script](fit.py) recomputes calibration features from the frozen head order and pinned models. It does not select heads or tune weights on the evaluation prompts.
