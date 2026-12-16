# What one trailing space changes

**All three models were sensitive to one final space.** Of the 199 space-ending prompts in the main benchmark, removing it changed the pass decision for 45 on OLMo, 61 on Qwen and 153 on Gemma. These counts include gains and losses. Arithmetic is separate.

Only Gemma frequently began answers with HTML emphasis tags. Its response could contain the correct answer immediately after the tag and still fail. Across all three models the next-token check agreed with both native inference paths on all 1,821 inputs tested. The evidence points to the prompt boundary and first-token grading rule. This check does not establish equivalence on later decoding steps.

On each model’s fixed five-task set, the native Prefix Lens fit retained its overall Recall@10 lead in both formats. Gemma poetry alone is sensitive to the fit. The two saved fits reverse the ranking on the same poems. Keep the released scores and these exploratory checks separate.

## What we changed

Each run uses the same raw completion format, frozen lens parameters, token masks, and prompt order in both conditions. We remove one final ASCII space when present. No chat template is applied. The input is unchanged on 297 of the 551 items per model, including every typo and association prompt. These repeated conditions share one computation.

The correctness filter asks what the model predicts next. Recall@10 asks whether a lens recovers an intermediate concept. A change in the first measure can change the set of examples used for the second.

## Which completions pass the J++ filter?

The model must put the expected answer or one of its leading subwords first. The grader ignores leading whitespace inside the predicted token and rejects a token consisting only of whitespace. The table includes the entire source set before excluding development cases. Arithmetic uses this check as a diagnostic only.

| Task | Model | Prompts | Original pass | Trimmed pass | New passes | New failures | Changed first token |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Poetry | OLMo | 98 | 51 | 69 | 22 | 4 | 45 |
| Poetry | Qwen | 98 | 81 | 90 | 12 | 3 | 18 |
| Poetry | Gemma | 98 | 1 | 94 | 93 | 0 | 97 |
| Multihop | OLMo | 93 | 14 | 14 | 9 | 9 | 80 |
| Multihop | Qwen | 93 | 52 | 42 | 12 | 22 | 60 |
| Multihop | Gemma | 93 | 31 | 32 | 24 | 23 | 83 |
| Multilingual | OLMo | 107 | 24 | 25 | 1 | 0 | 17 |
| Multilingual | Qwen | 107 | 80 | 88 | 10 | 2 | 16 |
| Multilingual | Gemma | 107 | 75 | 88 | 13 | 0 | 19 |
| Arithmetic | OLMo | 55 | 24 | 0 | 0 | 24 | 55 |
| Arithmetic | Qwen | 55 | 42 | 1 | 1 | 42 | 55 |
| Arithmetic | Gemma | 55 | 39 | 3 | 3 | 39 | 55 |

## Poetry

A poem ends in an unfinished line. The expected answer is its missing rhyme. On 97 of 98 items the prompt ends in a space. All three tokenizers encode that final space separately. When they tokenize the completed line, that same space attaches to the first part of the rhyme. The remaining poem ends in a hyphen.

| Model | Tag first | Right rhyme after tag | First whole word, original | Allow one tag, original | First whole word, trimmed |
| --- | --- | --- | --- | --- | --- |
| OLMo | 0 | 0 | 51 | 51 | 69 |
| Qwen | 0 | 0 | 81 | 81 | 90 |
| Gemma | 92 | 91 | 2 | 93 | 94 |

The whole-word diagnostic checks the beginning of a greedy continuation of up to three tokens. It is case sensitive. The optional formatting rule ignores just one opening tag from `em`, `strong`, `b` or `i`. We developed this diagnostic after seeing the Gemma outputs. A valid alternative rhyme still fails if it differs from the benchmark word.

### Does the model also insert markup on other tasks?

| Model | Task | Prompts | Tag first, original | Expected answer after tag | Tag first, trimmed |
| --- | --- | --- | --- | --- | --- |
| Gemma | Poetry | 98 | 92 | 91 | 0 |
| Gemma | Multihop | 93 | 49 | 29 | 0 |
| Gemma | Multilingual | 107 | 18 | 10 | 0 |

Only rows with at least one of the four tags as the first token are shown. A tag hides the following word from the first-token grader even when that word is correct. Other failures reflect different predictions.

| Model | Prompt ID | Expected | First token | Original continuation | Trimmed first token | Trimmed continuation |
| --- | --- | --- | --- | --- | --- | --- |
| OLMo | couplet-stone-bone | bone | `"3"` | `"3 gnom"` | `" bone"` | `" bone.\n\nA"` |
| Qwen | couplet-throne-alone | alone | `"........................"` | `"........................\n\n<think>"` | `" alone"` | `" alone.\n\n"` |
| Gemma | couplet-breath-death | death | `"<em>"` | `"<em>death</em>"` | `" death"` | `" death.\n\n"` |
| Gemma | amazon-language | Portuguese | `"<strong>"` | `"<strong>Portuguese</strong>"` | `" Portuguese"` | `" Portuguese.\n\n"` |
| Qwen | spider-legs | 8 | `"8"` | `"8.\n"` | `" "` | `" 8."` |

Quoted strings preserve whitespace. The continuation includes the first token. On numeric prompts, two continuations can show the same digits but receive different grades when the first token is a space.

### Recall@10 on eligible poems

| Model | Cohort | Test poems | J++ | Prefix Lens |
| --- | --- | --- | --- | --- |
| OLMo | Original filter | 41 | 4/41 (9.76%) | 8/41 (19.51%) |
| OLMo | Trimmed filter | 59 | 3/59 (5.08%) | 11/59 (18.64%) |
| OLMo | No correctness filter | 88 | 7/88 (7.95%) | 13/88 (14.77%) |
| Qwen | Original filter | 65 | 21/65 (32.31%) | 29/65 (44.62%) |
| Qwen | Trimmed filter | 76 | 24/76 (31.58%) | 33/76 (43.42%) |
| Qwen | No correctness filter | 82 | 26/82 (31.71%) | 34/82 (41.46%) |
| Gemma | Original filter | 0 | — | — |
| Gemma | Trimmed filter | 93 | 39/93 (41.94%) | 45/93 (48.39%) |
| Gemma | No correctness filter | 97 | 41/97 (42.27%) | 46/97 (47.42%) |

The lens reads the newline at the end of the first line. All 294 model–poem pairs had identical input IDs through that point. We reused the same ranks for both formats. Only the eligibility filter can change a poetry score. The original development cases remain excluded, including the single Gemma fitting poem.

### Does the Gemma result hold for both saved fits?

| Saved fit | J++ unfiltered | Prefix unfiltered | J++ matched | Prefix matched |
| --- | --- | --- | --- | --- |
| Native BF16 | 41/97 | 46/97 | 39/93 | 45/93 |
| V100 | 42/97 | 31/97 | 40/93 | 30/93 |

We applied the same list of poems passing the new native trimmed filter to both archives. Both omit the same development poem. These rows use previously saved first-line ranks. There was no new V100 inference. The direction of the gain changes even on identical poems. The two Prefix Lens fits share 38 of 59 selected heads. Both the fitted parameters and the numerical implementation differ, so this comparison cannot attribute the difference to hardware alone.

The earlier report used native results for OLMo and V100 results for Qwen and Gemma. This audit uses native BF16 for all three. For example, the archived native Qwen Prefix score was 29/65 on poetry and the V100 score was 28/65. See the [separate backend records](../implicit-report/readouts.csv).

## How numerical answers differ

All 254 affected items per model fall into two groups. For 174 word answers, joining the target to the prompt changes the tokenization of the final space. For 80 digit answers, the space stays separate. This breakdown uses the answer for diagnosis only. The two tested formatting rules are independent of the answer.

| Model | Task | Answer | n | Pass original | Pass trimmed | Whitespace first after trim | Whole original | Whole trimmed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| OLMo | Multihop | Digits | 31 | 9 | 0 | 25 | 9 | 6 |
| OLMo | Multihop | Words | 52 | 0 | 9 | 0 | 0 | 9 |
| Qwen | Multihop | Digits | 31 | 21 | 0 | 27 | 20 | 18 |
| Qwen | Multihop | Words | 52 | 21 | 32 | 0 | 21 | 32 |
| Gemma | Multihop | Digits | 31 | 23 | 0 | 16 | 22 | 11 |
| Gemma | Multihop | Words | 52 | 0 | 24 | 0 | 0 | 24 |
| OLMo | Arithmetic | Digits | 49 | 24 | 0 | 44 | 23 | 21 |
| OLMo | Arithmetic | Words | 6 | 0 | 0 | 3 | 0 | 0 |
| Qwen | Arithmetic | Digits | 49 | 42 | 0 | 43 | 41 | 35 |
| Qwen | Arithmetic | Words | 6 | 0 | 1 | 5 | 0 | 1 |
| Gemma | Arithmetic | Digits | 49 | 39 | 0 | 49 | 37 | 35 |
| Gemma | Arithmetic | Words | 6 | 0 | 3 | 2 | 0 | 3 |

A standalone space before a number fails the one-token check even if the following token gives the correct answer. A matching first digit can also pass when later digits are wrong. The whole-answer columns check the expected answer at the beginning of the first three generated tokens after leading whitespace. Long completions can be truncated by this diagnostic.

## What happens to the readouts on identical items?

This table freezes the exact original test prompt IDs for each model. Both columns for a given lens score the very same items even if a model changes its answer. Each prompt gets the fraction of its intermediate targets found in the top ten on any list. Arithmetic scores the first intermediate number only, on the original scoreable set. The standard five-task average excludes arithmetic.

| Model | Task | n | New lens inputs | J++ original | J++ trimmed | Prefix original | Prefix trimmed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| OLMo | Poetry | 41 | 0 | 9.76% | 9.76% | 19.51% | 19.51% |
| Qwen | Poetry | 65 | 0 | 32.31% | 32.31% | 44.62% | 44.62% |
| Gemma | Poetry | 0 | 0 | — | — | — | — |
| OLMo | Multihop | 12 | 7 | 87.50% | 83.33% | 100.00% | 100.00% |
| Qwen | Multihop | 40 | 31 | 95.00% | 88.75% | 97.50% | 93.75% |
| Gemma | Multihop | 24 | 18 | 87.50% | 81.25% | 83.33% | 91.67% |
| OLMo | Multilingual | 20 | 2 | 45.00% | 47.50% | 72.92% | 74.17% |
| Qwen | Multilingual | 65 | 5 | 82.69% | 83.08% | 97.69% | 97.31% |
| Gemma | Multilingual | 60 | 0 | 62.50% | 62.50% | 91.25% | 91.25% |
| OLMo | Typo | 77 | 0 | 98.70% | 98.70% | 89.61% | 89.61% |
| Qwen | Typo | 77 | 0 | 98.70% | 98.70% | 96.10% | 96.10% |
| Gemma | Typo | 77 | 0 | 97.40% | 97.40% | 93.51% | 93.51% |
| OLMo | Association | 77 | 0 | 9.09% | 9.09% | 24.68% | 24.68% |
| Qwen | Association | 82 | 0 | 51.22% | 51.22% | 57.32% | 57.32% |
| Gemma | Association | 82 | 0 | 34.15% | 34.15% | 51.22% | 51.22% |
| OLMo | Arithmetic | 55 | 55 | 78.18% | 47.27% | 90.91% | 58.18% |
| Qwen | Arithmetic | 54 | 54 | 83.33% | 79.63% | 98.15% | 96.30% |
| Gemma | Arithmetic | 54 | 54 | 88.89% | 83.33% | 88.89% | 92.59% |

## When both the cohort and readout change

This comparison rechecks eligibility in each format first. The two cohorts can differ, so gains combine selection and representation effects. Empty cells have no eligible examples. These are exploratory estimates on the original frozen readers. The development split is fixed and there was no refitting.

| Model | Task | Original n | Trimmed n | Both n | J++ original | J++ trimmed | Prefix original | Prefix trimmed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| OLMo | Multihop | 12 | 14 | 5 | 95.83% | 64.29% | 100.00% | 75.00% |
| Qwen | Multihop | 42 | 38 | 27 | 94.05% | 77.63% | 97.62% | 85.53% |
| Gemma | Multihop | 25 | 30 | 7 | 88.00% | 63.33% | 84.00% | 83.33% |
| OLMo | Multilingual | 20 | 21 | 20 | 45.00% | 46.43% | 74.17% | 74.21% |
| Qwen | Multilingual | 64 | 72 | 62 | 82.42% | 84.38% | 97.66% | 97.92% |
| Gemma | Multilingual | 60 | 73 | 60 | 62.50% | 63.01% | 91.25% | 91.78% |

## How stable is the overall comparison?

Each task gets equal weight. Arithmetic is separate. The archived scores are the previous native results. The replay keeps the archived prompt IDs. The two filter rows recompute eligibility in each format. The fixed set includes all scoreable items outside the original fit, even when the model answers incorrectly. Scores across different task counts are not directly comparable.

| Model | Protocol | Tasks | Prompts | J++ | Prefix Lens | Gain (pp) |
| --- | --- | --- | --- | --- | --- | --- |
| OLMo | Archived results | 5 | 227 | 50.01% | 61.08% | +11.07 |
| OLMo | Replay on archived items | 5 | 227 | 50.01% | 61.34% | +11.33 |
| OLMo | Original filter | 5 | 227 | 51.68% | 61.59% | +9.92 |
| OLMo | Trimmed filter | 5 | 248 | 44.72% | 56.43% | +11.71 |
| OLMo | Fixed set, original | 5 | 436 | 39.77% | 49.24% | +9.47 |
| OLMo | Fixed set, trimmed | 5 | 436 | 37.72% | 47.97% | +10.25 |
| Qwen | Archived results | 5 | 329 | 71.98% | 78.65% | +6.66 |
| Qwen | Replay on archived items | 5 | 329 | 71.98% | 78.65% | +6.66 |
| Qwen | Original filter | 5 | 330 | 71.74% | 78.66% | +6.92 |
| Qwen | Trimmed filter | 5 | 345 | 68.70% | 76.06% | +7.36 |
| Qwen | Fixed set, original | 5 | 407 | 70.65% | 76.74% | +6.09 |
| Qwen | Fixed set, trimmed | 5 | 407 | 68.38% | 74.91% | +6.53 |
| Gemma | Archived results | 4 | 243 | 70.49% | 80.24% | +9.74 |
| Gemma | Replay on archived items | 4 | 243 | 70.39% | 79.83% | +9.44 |
| Gemma | Original filter | 4 | 244 | 70.51% | 79.99% | +9.48 |
| Gemma | Trimmed filter | 5 | 355 | 59.97% | 73.65% | +13.68 |
| Gemma | Fixed set, original | 5 | 427 | 61.39% | 71.77% | +10.38 |
| Gemma | Fixed set, trimmed | 5 | 427 | 61.62% | 73.58% | +11.96 |

## Validation against native inference

| Checkpoint | Lists per lens | Template available | Applied | Poem starts with | Longest input (tokens) |
| --- | --- | --- | --- | --- | --- |
| OLMo 3 7B Instruct | 31 | Yes | No | `<\|endoftext\|>` | 44 |
| Qwen3.6-27B | 63 | Yes | No | `A` | 41 |
| Gemma 4 31B | 59 | No | No | `<bos>` | 42 |

These are raw continuation tasks. Inserting chat roles would move the prompt boundary and change the task. We checked the token sequence and readout position against an independent tokenization and compared the original readout IDs with the saved evaluation files. No prompt reached the 512-token limit.

| Model | Checks | Native top 1 agrees | Cached generation agrees | Cached grades agree | Exact logits | Archived test n | Changed J++ scores | Changed Prefix scores |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| OLMo | 607 | 607 | 607 | 607 | 605 | 227 | 0 | 1 |
| Qwen | 607 | 607 | 607 | 607 | 603 | 329 | 0 | 0 |
| Gemma | 607 | 607 | 607 | 607 | 596 | 243 | 1 | 2 |

For each model we checked 353 original prompts and 254 distinct trimmed variants. We compared the J++ reconstruction of the final logits against the native model forward pass with caching off and the first generated token with caching on. All three checks used the same token IDs. Three generated tokens were recorded where possible. Typo and association have no answer filter and receive lens readouts only.

Comparing the [earlier Gemma poetry run](../gemma-poetry-audit/REPORT.md) and this run on NVIDIA GeForce RTX 3090, 195/195 first tokens, 195/195 pass decisions and 195/195 short continuations agreed. See [per-input agreement](gemma_overlap.csv).

Archived scores were produced separately. The paired tests here use the same model instance in each arm. Small numerical differences can change borderline ranks. Archive comparisons count a change in a prompt’s average Recall@10. A separate comparison to the archived eligibility files is in [completion grades](completion_grades.csv).

The fresh original-format pass flags differed from the saved files on four OLMo, four Qwen and one Gemma prompt across the six tasks. All poetry grades matched. One OLMo and three Gemma prompts changed their archived readout score for one lens. The paired comparisons use the fresh scores on both sides. The cause of the archived differences has not been isolated.

The first Gemma attempt on two L40S GPUs hit a CUDA indexing assertion during cached decoding. A diagnostic retry stalled. We excluded both attempts and completed the comparison on three RTX 3090 GPUs. This does not certify the failed two-card configuration.

## Scope and recommendation

Keep the exact released format for reproductions. Report paired sensitivity separately. For a new evaluation, fix the formatting before looking at test labels, score the first substantive answer over enough tokens, and also report lens recall on a fixed prompt set. A label-dependent choice of formatting could leak the answer type.

The 29 original swap prompts with a trailing space also appear in multihop. Reported changes here cover ordinary completions. The swap experiment uses a different masked top-rank test and requires its own interventions. The expanded 791-prompt readout set has no final ASCII spaces. No causal or suppression trials were changed.

[Prompt records](per_prompt.csv) · [All recall cohorts](recall.csv) · [Completion checks](completion_grades.csv) · [Decoder agreement](validation.csv) · [Reproduction](../../experiments/format/README.md)
