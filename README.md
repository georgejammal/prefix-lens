# Prefix Lens

**Can we recover a concept that a language model uses without saying it?** Ask what language people speak in the country that contains São Paulo. A model can answer *Portuguese* without writing *Brazil*. Prefix Lens looks for *Brazil* in what the model has read from the prompt. The reader receives no target word at inference.

[Reader](lens/reader.py) · [Fitted weights](weights/) · [Evaluation](evaluate.py) · [Benchmark inputs](benchmark/) · [Reproduction](#reproduce-the-results)

![Five-task macro Recall@10 for all-layer J++ and Prefix Lens. OLMo 44.72 versus 56.43, Qwen 68.70 versus 76.06, Gemma 59.97 versus 73.65.](results/recall.svg)

| Model | Prompts | Projections per method | All-layer J++ | Prefix Lens | Gain in points | Paired 95% interval for gain |
|---|---:|---:|---:|---:|---:|---:|
| OLMo 3 7B Instruct | 248 | 31 | 44.72% | **56.43%** | +11.71 | +7.49 to +16.42 |
| Qwen3.6-27B | 345 | 63 | 68.70% | **76.06%** | +7.36 | +3.59 to +11.18 |
| Gemma 4 31B | 355 | 59 | 59.97% | **73.65%** | +13.68 | +9.64 to +17.83 |

Each model uses the same prompts, vocabulary mask, accepted token forms and number of vocabulary projections for both readers. One projection decodes one vector into one ranked list, even when multiple vectors share a batch. Equal counts control how many lists the grader can inspect. Runtime and training costs can differ.

## Recall@10 by task

Each cell gives **all-layer J++ → Prefix Lens** in percent. The higher score is bold.

| Task | OLMo 3 7B | Qwen3.6-27B | Gemma 4 31B |
|---|---:|---:|---:|
| Multihop | 64.29 → **75.00** | 77.63 → **85.53** | 63.33 → **83.33** |
| Multilingual | 46.43 → **74.21** | 84.38 → **97.92** | 63.01 → **91.78** |
| Typo | **98.70** → 89.61 | **98.70** → 96.10 | **97.40** → 93.51 |
| Association | 9.09 → **24.68** | 51.22 → **57.32** | 34.15 → **51.22** |
| Poetry | 5.08 → **18.64** | 31.58 → **43.42** | 41.94 → **48.39** |

Multilingual prompts show the largest gain on all three models. Typo correction favors J++ on all three. Some cohorts are small, particularly OLMo multihop with 14 prompts.

**Protocol.** We use the [J++ benchmark](third_party/jpp_lens/README.md) as plain completions. We remove one trailing ASCII space when present, apply the first-token correctness check where required, exclude calibration items and keep scoreable targets. This boundary matters for the model's first token and especially for Gemma poetry. The [prompt audit](results/format-audit-v1/REPORT.md) explains the effect. All headline scores come from the same native BF16 protocol.

| Model | Multihop | Multilingual | Typo | Association | Poetry | Targets |
|---|---:|---:|---:|---:|---:|---:|
| OLMo | 14 | 21 | 77 | 77 | 59 | 310 |
| Qwen | 38 | 72 | 77 | 82 | 76 | 565 |
| Gemma | 30 | 73 | 77 | 82 | 93 | 577 |

A target counts as recovered when any accepted token reaches rank 10 or better on any list. Rank is one plus the number of strictly higher scores. We average hits over targets within a prompt, prompts within a task, and the five tasks equally. We compute gains before rounding and resample paired prompts within each task 10,000 times for percentile intervals. These are exploratory results. Benchmark feedback informed method development, and the intervals describe prompt variation only.

[Scores and intervals](results/recall.csv) · [OLMo ranks](results/olmo/target_ranks.csv) · [Qwen ranks](results/qwen/target_ranks.csv) · [Gemma ranks](results/gemma/target_ranks.csv)

## How Prefix Lens works

All-layer J++ decodes the current block output once for every fitted intermediate map. Prefix Lens uses the same number of readouts. Each readout combines the current block output with what one attention head at that block has retrieved from earlier tokens.

### 1. Isolate one head’s contribution from the prefix

At the designated readout position `t`, use the current query of a selected head and the visible keys and values from its block. Compute attention over every visible key, including the current one. Sum only the earlier values. The head keeps its original attention mass.

```text
attention = softmax(scaled query–key scores through position t)
past      = sum(attention[p] × value[p] for p < t)
write     = output projection for this head applied to past
```

The keys and values can come from the model’s KV cache. The reader still needs the current query and attention normalization. It does not need earlier residual streams. The [implementation](lens/reader.py) applies Qwen’s gate, the attention normalization used by OLMo and Gemma, and Gemma’s layer scale where applicable. It checks that the full set of head contributions reconstructs the observed attention output.

### 2. Map the two vectors into a common space

For a head at block `j`, use that block’s frozen J++ map for both vectors and RMS-normalize each separately.

```text
h = RMS_normalize(J[j] @ current_block_output)
c = RMS_normalize(J[j] @ write)
```

The current state describes the computation so far. The isolated write describes what this head brought forward. Using a map fitted on block outputs for an isolated write is an approximation.

### 3. Combine the vectors and decode once

$$
z = \frac{h+c}{2} + U\big((P h) \odot (Q c)\big).
$$

The average preserves information from both vectors. The learned matrices **P** and **Q** each extract 96 features. Multiplying corresponding features lets a signal in the current state amplify or suppress a signal from the prefix. **U** maps those products back to the model width. All selected heads in a model share the same three matrices.

Apply the model’s final normalization, vocabulary head and exclusion mask to each resulting vector. This yields one ranked vocabulary list per head. The same lists serve every target in a prompt.

## Head selection and fitting

We rank heads on development prompts, giving equal weight to each task. Each step favors the head that recovers the most remaining target weight in its top ten. The selection procedure uses a head’s marginal effect on the block MLP. At inference the fixed reader uses the attention write directly. The head order and fitted matrices are the same for every prompt.

| Model | Selected heads | Distinct blocks | Width | General fit prompts | Arithmetic fit prompts | Fitted weights |
|---|---:|---:|---:|---:|---:|---|
| OLMo | [31](benchmark/olmo/heads.json) | 19 | 4,096 | 54 | 96 | [Download](weights/olmo.safetensors) |
| Qwen | [63](benchmark/qwen/heads.json) | 13 | 5,120 | 80 | 40 | [Download](weights/qwen.safetensors) |
| Gemma | [59](benchmark/gemma/heads.json) | 26 | 5,376 | 59 | 40 | [Download](weights/gemma.safetensors) |

Each model uses 64 heads during fitting. At inference we take the first heads in the frozen order up to the matched budget. Only full-attention blocks supply Qwen heads. Gemma used one additional development poem for head selection. It lacked a same-task negative example for fitting.

The [training objective](lens/fitting.py) rewards a margin over an alternative arithmetic answer or a same-task negative centroid. It emphasizes the eight largest margins, also rewards the mean margin, and penalizes drift from the average of the two vectors. The model weights, vocabulary head and layer maps stay frozen. We initialize U to zero and train P, Q and U for 12 epochs with AdamW at a learning rate of 0.00015.

## What does a hit establish?

A hit shows that a representation can be decoded. It leaves open whether the model used the concept, assigned it the right role or preferred it over a competing answer.

For example, in `(2 + 3) × 4`, the intended intermediate is **5** and a plausible competing intermediate is **12**. We compare the best ranks of the two numbers across the same lists. A win requires the intended number in the top ten and at least as high as its competitor. A strict win excludes ties. We chose the tie-inclusive rule after seeing OLMo results and report both.

| Model | Top-ten hits | Wins including ties | Strict wins |
|---|---:|---:|---:|
| OLMo | 43 → 50 of 55 | 38 → 39 of 55 | 37 → 29 of 55 |
| Qwen | 45 → 53 of 54 | 35 → 37 of 52 | 31 → 18 of 52 |
| Gemma | 48 → 48 of 54 | 40 → 41 of 52 | 35 → 33 of 52 |

Each arrow runs from J++ to Prefix Lens. Competitor comparisons require token forms for both numbers. Prefix Lens ties more often, and J++ wins more strict comparisons on all three models. [Arithmetic results and paired controls](results/controls.csv)

### Further tests

These studies use Prefix Lens as a fixed reader. The role and sentence diagnostics include separate supervised probes. Each report documents its own evaluation set and controls.

| Question | Evidence |
|---|---|
| Can attention distinguish who did what before the model sees a question? | [Attention study](results/roles/Role-Attention.pdf) · [Figures](results/roles/figures) · [Role reversals](results/roles/tables/reversal-counts.csv) |
| Can a decoder recover two implicit participants and their action? | [Sentence study](results/implicit-report/REPORT.md) · [Country results](results/implicit-report/countries.csv) |
| Does an intervention change the answer? | [Intermediate swaps](results/implicit-report/swaps.csv) · [Attention interventions](results/roles/tables/olmo-intervention.csv) |
| What happens under instructions to avoid a topic? | [Suppression](results/implicit-report/suppression.csv) · [Depth controls](results/implicit-report/same_depth.csv) |
| How does recovery transfer to additional prompts? | [Input provenance](experiments/implicit/DATA.md) · [Expanded benchmark](results/implicit-report/readouts.csv) |

## Reproduce the results

**Check the saved results on CPU.** The following uses Python 3.12 and the standard library to verify all three checkpoints, head lists, evaluation cohorts, per-target ranks, macro scores and arithmetic controls.

```sh
python -m unittest -v test_prefix_lens
```

**Evaluate the fitted reader.** Use BF16-capable CUDA hardware. The [loader](prefix_lens.py) uses pinned model and J++ map revisions. For Gemma, set `IP_GEMMA_READY` to the [local snapshot manifest](experiments/README.md#collect-fresh-measurements-on-slurm) and expose two to four GPUs. All three Prefix Lens checkpoints are included.

```sh
python -m pip install -r requirements.txt
python evaluate.py olmo --output runs/olmo.json
python evaluate.py qwen --output runs/qwen.json
python evaluate.py gemma --output runs/gemma.json
```

The default split is the five-task benchmark in the chart. Use `--split official` for arithmetic or `--split contrast` and `--split same_test` for paired controls. The CLI scores Prefix Lens. The paired J++ results come from the saved Slurm measurements. Hardware, batching and BF16 rounding may affect individual ranks.

**Rebuild the tables and figure from saved measurements.** Use a separate Python 3.12 environment. The [experiment guide](experiments/README.md) covers checksum verification, offline use and fresh Slurm collection.

```sh
python -m pip install -r experiments/roles/requirements.txt
python experiments/replay.py all
python experiments/benchmark.py runs/all/outputs --out runs/benchmark
python experiments/figure.py
```

**Optional refit.** Run `python fit.py gemma --output runs/gemma.safetensors` and supply the resulting path to `evaluate.py` with `--checkpoint`. The same commands accept `olmo` or `qwen`. Fitting uses the saved calibration cases and head order.
