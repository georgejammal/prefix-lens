# Prefix Lens

**Can we recover an unspoken concept from what the model attends to?** Prefix Lens pairs a current hidden state with one earlier token’s contribution to attention. It samples these pairs without knowing the target and uses the existing KV cache, so it needs no history of past hidden states.

[Two-page paper](paper/Prefix-Lens.pdf) · [Method](prefix_lens.py) · [Evaluation](evaluate.py) · [Results by task](results/recall.csv)

![Macro Recall@10 on Qwen and OLMo. Light bars show seven layers and dark bars show all eligible layers.](paper/recall.png)

Light bars use seven layers. Dark bars use all eligible layers. Error bars show 95% bootstrap intervals from 10,000 resamples of prompts within each task, with sampled pairs held fixed.

| Macro Recall@10 | Qwen3.6-27B | OLMo-3-7B-Instruct |
|---|---:|---:|
| J++ · 7 layers | 59.36% | 42.94% |
| J++ · all layers | 72.06% | 50.01% |
| Prefix Lens · 7 full-attention layers | 84.51% | 65.92% |
| **Prefix Lens · all layers** | **87.55%** | **79.29%** |

Both models gain most on **poetry** over all-layer J++, with +33.8 percentage points on Qwen and +51.2 on OLMo. On **association**, the gains are +28.0 and +36.4 points. Using seven full-attention layers costs 3.03 points on Qwen and 13.37 on OLMo. The comparisons use different readout budgets. Each baseline reads one state per layer, while Prefix Lens draws 1,000 pairs.

## How it works

For example, the answer to “Which continent contains the world's smallest country?” is *Europe*. The intermediate concept is *Vatican*. On this prompt all 63 current-token J++ readouts missed Vatican in their top ten. One Prefix Lens pair ranked it first.

1. **Sample a pair.** Choose a current block output at layer `i`, an attention layer `j`, and a strictly earlier position `p`. In the example, `i = 25`, `j = 39`, and `p` is seven tokens back.
2. **Isolate a contribution.** At layer `j`, score all cached keys with the current query and apply softmax over positions for each head. Weight token `p`’s values, concatenate heads and apply the output projection. The implementation accounts for Qwen’s gate and OLMo’s shared attention normalization.
3. **Combine and decode.** Apply the frozen J++ map for each source layer, RMS-normalize each result separately and take their mean. Decode with the model’s final normalization and vocabulary head. Applying a map fitted on block outputs to an isolated attention contribution is an approximation.

The sampler uses seed `2026121207 + prompt_index` and draws without replacement until the pool is exhausted. For seven layers and a visible prefix of length `T`, there are only `49 × (T − 1)` distinct pairs. We reuse scores for repeats. Both models have a median of 735 distinct pairs in this setting.

## Run

Use Python 3.12 and a BF16-capable CUDA setup for the full evaluation. The two models and their frozen maps download on demand at pinned revisions. Qwen splits across two visible GPUs if available, staging transfers through host memory. OLMo runs on one. The offline tests use small random models and saved ranks, with no checkpoint downloads.

```bash
python -m pip install -r requirements.txt
python -m unittest -v

python evaluate.py qwen --output runs/qwen.json
python evaluate.py olmo --output runs/olmo.json
python evaluate.py qwen --layers 7 --output runs/qwen-seven.json
python evaluate.py olmo --layers 7 --output runs/olmo-seven.json
```

Use `--budget 100` for a smaller draw. [Per-target ranks](results/ranks.csv) cover budgets of 100, 200, 300, 500 and 1,000. For integration, `read_step` in [prefix_lens.py](prefix_lens.py) accepts one unpadded current token and a populated KV cache. It advances the cache once and returns the native model output and the readout vectors. The full prefix must fit in the chosen attention windows.

## Evaluation

The [frozen inputs](benchmark/) cover 329 Qwen prompts and 227 OLMo prompts across five tasks. Labels enter only during scoring. A target counts as recovered if **any** readout ranks an accepted token in the top ten after masking. Rank is one plus the number of strictly higher scores. We average over targets within a prompt, then prompts within a task, then the five tasks equally. This measures coverage across lists. It does not establish which concept the model used.

| Zero-based layers | Qwen | OLMo |
|---|---|---|
| Current states, all | 0–62 | 0–30 |
| Attention contributions, all | 3, 7, …, 59 | 0–30 |
| Both sources, seven | 7, 15, …, 55 | 3, 7, …, 27 |
| Seven-layer baselines | 8, 16, …, 56 | 4, 8, …, 28 |

**[Latency](results/latency.csv).** On two L40S GPUs, 1,000 pairs added 60.2 ms to a 101.6 ms cached Qwen decoding step. On one L40S, they added 31.9 ms to a 24.5 ms OLMo step. These synchronous measurements cover ten prompts with three repeats each and exclude prefill.

**[Intermediate swaps](results/swaps.csv).** In a separate target-aware intervention on 67 Qwen prompts, we edited up to 50 earlier inputs selected by the original concept’s rank. The replacement answer ranked first in 68.7% of cases with 44.5 hidden states edited on average. Seven-layer J++ reached 62.7% with 104.4 edits. Each method’s strength was selected on these same prompts. The CSV includes the full sweep.

This repository contains the Prefix Lens readout evaluator. Baseline, timing and swap results are archived measurements. The Qwen recall runs used saved attention contributions. The evaluator reconstructs them from the live cache. Hardware, batching and BF16 rounding can change individual ranks. See [third_party/jpp_lens](third_party/jpp_lens/) for upstream code, data, attribution and checkpoint links.
