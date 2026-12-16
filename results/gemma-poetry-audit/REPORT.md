# Gemma 4 31B poetry audit

**A trailing space changed which poems were eligible.** With the released prompt format, Gemma opened an HTML emphasis tag on 92 of 98 poems. In 91 of those 92 cases, the expected rhyme immediately followed that tag. The J++ correctness rule checks only the first token. It therefore rejected an answer such as `<em>death</em>` after seeing `<em>`.

The base checkpoint supplied no chat template. Both prompt variants use a single beginning-of-sequence token. The original grader, the native uncached forward pass and cached greedy generation selected the same first token in all 195 distinct inputs. The 97 prompts with a final space were each tested twice. The remaining prompt ended in a hyphen and was tested once. Four comparisons had small differences in logits, with no change in the first token. The reproduction matched all 98 archived eligibility decisions.

| Completion check | Accepted out of 98 | Outside original fit | All-layer J++ Recall@10 | Prefix Lens Recall@10 |
|---|---:|---:|---:|---:|
| Original prompt and first-token grade | 1 | 0 | Undefined | Undefined |
| Remove final ASCII space and use original grade | 94 | 93 | 39/93 (41.94%) | 45/93 (48.39%) |
| Original prompt, allow one leading emphasis tag and check the first word | 93 | 92 | 38/92 (41.30%) | 44/92 (47.83%) |
| No correctness filter | All 98 | 97 | 41/97 (42.27%) | 46/97 (47.42%) |

The first-word check uses up to three generated tokens and accepts one optional opening tag from `em`, `strong`, `b` and `i`. It was devised after observing the markup. On the trimmed prompts, all 94 first-token passes also produced the full expected word first.

## Interpretation

The model is graded at the end of the incomplete second line. Both lenses read at the newline ending the first line. Every readout prefix stayed identical, including all 97 saved evaluation prefixes. We reused the native 59-list rankings and excluded the original fitting poem, `couplet-known-grown`. The original four-task score remains unchanged. The alternate figures are diagnostic because the fitting split and readers were frozen and the prompt change was investigated after seeing the original grades.

For a new matched study, declare the whitespace convention before grading and apply it across models. Keep the exact released prompt protocol as a separate comparison. Other tasks can read directly at the final token, where removing whitespace may also change the lens inputs.

[Per-poem evidence](per_poem.csv) · [Raw predictions](predictions.json) · [Reproduction steps](../../experiments/format/README.md)
