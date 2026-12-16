# Can a lens reconstruct an implicit sentence?

This study asks whether a readout can identify two implicit entities and recover their roles. It also tests how much causal influence their representations have on model answers. All three models use a fixed bank of attention heads and a shared low-rank interaction in Prefix Lens. The baseline is all-layer J++. All models ran on TAU Slurm GPU workers.

**Interpretation.** A top-ten hit establishes recoverability somewhere in a collection of lists. A correct ordered sentence must commit to three words. A causal trial must change the model's own next answer. These criteria can disagree. The strongest sentence result uses an explicit vocabulary restriction and a known sentence frame.

## What the evidence supports

- The all-layer Prefix reader raises macro Recall@10 within each model. The gains are uneven by task. Typos decline on all three.
- OLMo recovers 76 of 112 country sentences after filtering. It recovers two without the country list. On those prompts the second name is frequently absent from the second list.
- Active-only Prefix training gives 264/264 correct actors in active voice and 0/264 in passive voice for each model. After a mixed fit the trigram control also gets the actor right, so the actor result can be explained by syntax. Noun recovery and new verb paraphrases remain separate tests.
- Removing the overlap between the two clue vectors increases exact retelling counts on new passive wording by 17 on OLMo, six on Qwen and 30 on Gemma. With the same subtraction, J++ leads on Qwen (224 vs 200). The Qwen change relative to the original Prefix decoder is small and uncertain.
- The selected geographic sites show much more positional specificity on Gemma than on Qwen. OLMo’s most convincing sparse intervention transfers attention from a donor. Random positions, sham edits, repeated facts and alternative donor questions matter to interpretation.
- These results support structured decoding of specific implied propositions. They leave open whether the model represents a complete sentence in one place or in words at all.

## How the decoder works

The central experiment uses a hypothetical exchange between delegations. A delegation is identified by a city and represents its home country. The two country names and the action verb do not occur literally. One example reads “The first delegation comes from Tehran. The second comes from Bogota. The first will lend a hand to the second.” The prescribed retelling is “Iran will help Colombia.”

1. Save the reader vectors at the ends of both clues and at the end of the event. The code extracts the corresponding prefixes separately and reuses repeated prefixes.
2. Learn one scalar per list on 264 training prompts. Center each clue using its training mean. Ridge regression predicts high cosine similarity to the correct training noun's output embedding. Pool the vectors and apply the vocabulary head once per noun slot. No fitted weight depends on the test answers.
3. From final-position features, learn a linear kernel ridge classifier for action and order. This stage uses four known action classes. It needs no vocabulary projection. Swap the slot order when the second delegation acts.
4. For the constrained version, process clues in their original order. Pick the first country or territory in each existing top ten, requiring a distinct second answer. If a slot is empty the whole sentence is marked incorrect. The list has 252 entries and contains no city-to-country lookup. The unrestricted version takes each list's first entry.
5. Score exact ordered triples. Also require both members of a pair that exchanges agent and patient to be correct. The same-verb pairs share all surface words and noun clues. An actor-order classifier can exploit syntax. This is structured semantic decoding with supervision.

The first OLMo results motivated the country constraint. We then froze the rule and added 264 prompts using new cities from 12 countries, plus 112 prompts from eight further countries. All 376 use cities absent from the earlier delegation prompts. Here ‘new’ is relative to these sentence experiments. Names can occur in other benchmarks or pretraining. There are only 66 and 28 unordered country pairs, respectively. Each model is evaluated separately.

## Country sentences

All rows in this section use the V100 protocol so the new country prompts, the full vocabulary and the country filter can be compared on the same forward data. The comparison applies identical training supervision, filtering and projection budgets to each reader. Two output projections are needed for the nouns. This count does not include model forward passes or fitting.

| Model | Split | Raw Prefix | J++ filtered | Prefix filtered | Prefix both | Repeats allowed | Gap in pp [95%] |
| --- | --- | --- | --- | --- | --- | --- | --- |
| OLMo 3 7B | countries | 4/264 | 148/264 | 196/264 | 98/132 | 140/264 | +18.2 [7.58, 28.03] |
| OLMo 3 7B | held_cities | 14/264 | 58/264 | 168/264 | 84/132 | 146/264 | +41.7 [31.06, 52.27] |
| OLMo 3 7B | held_countries | 2/112 | 26/112 | 76/112 | 38/56 | 58/112 | +44.6 [26.79, 60.71] |
| OLMo 3 7B | syntax | 4/264 | 82/264 | 109/264 | 42/132 | 79/264 | +10.2 [1.52, 18.56] |
| Qwen3.6 27B | countries | 0/264 | 262/264 | 230/264 | 115/132 | 224/264 | -12.1 [-19.7, -5.3] |
| Qwen3.6 27B | held_cities | 0/264 | 110/264 | 60/264 | 30/132 | 60/264 | -18.9 [-27.27, -11.36] |
| Qwen3.6 27B | held_countries | 4/112 | 88/112 | 84/112 | 42/56 | 84/112 | -3.6 [-8.93, 0.0] |
| Qwen3.6 27B | syntax | 0/264 | 194/264 | 199/264 | 98/132 | 197/264 | +1.9 [-3.79, 6.82] |
| Gemma 4 31B | countries | 0/264 | 212/264 | 258/264 | 129/132 | 252/264 | +17.4 [9.85, 25.0] |
| Gemma 4 31B | held_cities | 12/264 | 242/264 | 234/264 | 117/132 | 234/264 | -3.0 [-9.85, 3.79] |
| Gemma 4 31B | held_countries | 2/112 | 96/112 | 108/112 | 54/56 | 104/112 | +10.7 [0.0, 23.21] |
| Gemma 4 31B | syntax | 0/264 | 190/264 | 249/264 | 119/132 | 247/264 | +22.3 [15.91, 29.55] |

Discovery uses the countries split. The two held splits were generated after fixing the constraint. Syntax changes action paraphrases and first/second to former/latter, with the original evaluation countries. It is a separate diagnostic. The paired intervals resample country pairs 3,000 times. They do not account for countries occurring in many pairs, for creating this task after inspecting other results, or for model selection.

### What about unfamiliar animal names?

Here the noun pair is implied by two descriptions and the verb is one of six paraphrased actions. The initial training set has 432 prompts. Novel and reserve each introduce 12 new animal labels. The reserve test came after inspecting Novel and before trying a semantic prior. The animal filter is a further retrospective control. It applies the same top-ten selection to every alphabetic, single-word entry of the WordNet animal noun class. Both directions of each pair are scored as separate prompts here.

| Model | Split | Prefix raw | Prefix top-ten coverage | J++ with animal list | Prefix with animal list |
| --- | --- | --- | --- | --- | --- |
| OLMo 3 7B | novel | 0/264 | 66/264 | 2/264 | 38/264 |
| OLMo 3 7B | reserve | 0/264 | 4/264 | 0/264 | 0/264 |
| Qwen3.6 27B | novel | 2/264 | 244/264 | 120/264 | 196/264 |
| Qwen3.6 27B | reserve | 2/264 | 42/264 | 18/264 | 20/264 |
| Gemma 4 31B | novel | 8/264 | 88/264 | 56/264 | 74/264 |
| Gemma 4 31B | reserve | 0/264 | 22/264 | 44/264 | 12/264 |

The open noun evaluation can only emit a single token per noun. All items remain in the denominator. The eligible field in open_words.csv shows the count with accepted single-token forms. A rank-ten presence is an upper bound for the constrained decoder. It counts both nouns in their assigned slots and the top predicted action.

## Auxiliary readout cohort

This study uses the original prompt endings to match the sentence and intervention controls. The [main five-task evaluation](../../README.md#recall10-by-task) uses a common trimmed prompt protocol, including held-out Gemma poetry.

The base reader uses a fixed set of heads. At each selected head we compute the weighted sum of previous values using the current token's actual attention weights, leaving self out after softmax. We apply that head's share of the attention output projection and the model-specific scaling. One Jacobian map transports the block output and that contribution into a common space. Write h and c for the independently RMS-normalized vectors. A shared three-matrix map returns

```
z = (h + c) / 2 + U ((P h) ⊙ (Q c))
```

P and Q each have 96 rows. Their two outputs multiply element by element. U maps the product back to model width. The ordinary final normalization, output head and vocabulary mask give one list for this head. The fit can learn which components interact. A J++ list instead uses one transported block output. All-layer J++ and Prefix use 31, 63 or 59 output projections on OLMo, Qwen and Gemma. Those counts refer to vocabulary lists at the readout position. A head can share a layer with another head. Extra supervision and head selection matter when interpreting the comparison.

The released set uses the correctness gate and model-specific fit split. We report the average fraction of recovered targets per prompt, and the mean of those averages across tasks. Each prompt uses the same lists for all targets. The gold label is consulted for evaluation.

| Model | Task | Prompts | J++ | Prefix | Gap (pp) | Paired 95% interval |
| --- | --- | --- | --- | --- | --- | --- |
| OLMo 3 7B | multihop | 12 | 87.5% | 100.0% | +12.5 | [0.0, 33.33] |
| OLMo 3 7B | multilingual | 20 | 45.0% | 72.9% | +27.9 | [18.75, 37.08] |
| OLMo 3 7B | typo | 77 | 98.7% | 88.3% | -10.4 | [-18.18, -3.9] |
| OLMo 3 7B | association | 77 | 9.1% | 24.7% | +15.6 | [7.79, 23.38] |
| OLMo 3 7B | poetry | 41 | 9.8% | 19.5% | +9.8 | [-2.44, 24.39] |
| OLMo 3 7B | Macro | 227 | 50.0% | 61.1% | +11.1 | — |
| Qwen3.6 27B | multihop | 40 | 95.0% | 97.5% | +2.5 | [-5.0, 10.0] |
| Qwen3.6 27B | multilingual | 65 | 82.7% | 97.7% | +15.0 | [10.77, 19.62] |
| Qwen3.6 27B | typo | 77 | 98.7% | 96.1% | -2.6 | [-6.49, 0.0] |
| Qwen3.6 27B | association | 82 | 50.0% | 57.3% | +7.3 | [-2.44, 17.07] |
| Qwen3.6 27B | poetry | 65 | 32.3% | 43.1% | +10.8 | [-3.08, 24.62] |
| Qwen3.6 27B | Macro | 329 | 71.7% | 78.3% | +6.6 | — |
| Gemma 4 31B | multihop | 24 | 87.5% | 87.5% | +0.0 | [-12.5, 12.5] |
| Gemma 4 31B | multilingual | 60 | 62.9% | 93.3% | +30.4 | [25.83, 35.42] |
| Gemma 4 31B | typo | 77 | 97.4% | 89.6% | -7.8 | [-14.29, -2.6] |
| Gemma 4 31B | association | 82 | 35.4% | 51.2% | +15.9 | [6.1, 25.61] |
| Gemma 4 31B | Macro-4 | 243 | 70.8% | 80.4% | +9.6 | — |

Typos are a consistent exception. Both methods see the same activations. A word already readable from the current token can be harder to retrieve after mixing in the prefix. Gemma's separate check on 97 unfiltered poetry prompts also favored J++ (43.3% vs 32.0%). Its four-task macro and the five-task results on other models cover different item sets.

## Expanded concept benchmark

Each score averages target hits within an item, then averages items. The released benchmark uses correctness filtering. For the new set we report the entire scoreable cohort first. The 433 geographic prompts contain 415 scoreable intermediate targets on these models. The 200 new association prompts use two clues per concept. Multilingual averages 158 questions with four target concepts each. No scored target token occurs in the corresponding input. Surface cues, translations, shared facts and obvious synonyms can still make the answers easy.

| Model | Task | Prompts | Groups | J++ | Prefix | Gap in pp [95%] | Prefix unseen labels |
| --- | --- | --- | --- | --- | --- | --- | --- |
| OLMo 3 7B | association | 200 | 100 | 17.0% | 54.0% | +37.0 [29.0, 45.0] | 53.5% |
| OLMo 3 7B | multihop | 415 | 59 | 43.4% | 97.1% | +53.7 [43.39, 64.92] | 97.1% |
| OLMo 3 7B | multilingual | 158 | 20 | 49.7% | 75.9% | +26.3 [23.59, 29.06] | 69.6% |
| Qwen3.6 27B | association | 200 | 100 | 94.0% | 99.5% | +5.5 [2.5, 9.5] | 99.5% |
| Qwen3.6 27B | multihop | 415 | 59 | 99.0% | 100.0% | +1.0 [0.0, 2.34] | 100.0% |
| Qwen3.6 27B | multilingual | 158 | 20 | 90.8% | 99.8% | +9.0 [6.09, 12.03] | 99.8% |
| Gemma 4 31B | association | 200 | 100 | 86.0% | 95.5% | +9.5 [6.0, 13.5] | 95.5% |
| Gemma 4 31B | multihop | 415 | 59 | 99.5% | 100.0% | +0.5 [0.0, 1.65] | 100.0% |
| Gemma 4 31B | multilingual | 158 | 20 | 57.1% | 98.3% | +41.1 [37.98, 44.06] | 99.4% |

Groups are concepts, countries or states, or antonym pairs. Unseen labels omit targets whose accepted token forms intersect any reader calibration target or decoy. This restriction can remove individual labels within a multilingual prompt. For multihop and multilingual, readouts.csv also gives a correct-answer cohort using the original next-token matcher. The matcher accepts a leading token fragment and is weaker than generating the complete answer.

## Three ways to distinguish recovery from use

- **Two-city reversal.** Both cities appear. Change the word selecting the requested stop. Compare the best rank of each implicit country or state within identical readout budgets. Both directions must recover the intended term in the top ten. The main convention credits ties. Requiring strict preference gives a second, more discriminating number. The retrospective support score sums reciprocal ranks for the top-ten appearances across lists. See rank_support.csv.
- **Coordinate swaps.** Use normalized vocabulary rows transported back through the layer map. Compute the pseudoinverse of the matrix formed by both directions. Preserve the component of the current activation outside their span, replace the two coordinates by the scaled reverse of the clean coordinates, and continue the forward pass. Count top-one replacement answers over all clean, eligible prompts, including reader misses. Only the source decides which sites to edit. The intended replacement determines the intervention. The original and expanded cohorts have different difficulty and are never pooled.
- **Attention transfers.** Compare clean donor and recipient attention sums over earlier positions. Add their difference at the input to the attention output projection, preserving the live self contribution. A scale of one adds the clean difference once. A scale of two extrapolates. Later layers can change in response to earlier edits. Only reciprocal clean pairs enter the same-task transfer test. Cross-task donors ask a different question about the relevant city. The no-copy subset excludes visible or generated replacement answers in the alternate donor, without requiring the donor's alternate answer to be correct. The stricter correct_other subset is reported separately.

### Cross-task donors, scale one

| Model | Subset | Selected heads | Matched random | Neutral donor | Gap in pp [95%] |
| --- | --- | --- | --- | --- | --- |
| OLMo 3 7B | no_copy | 56/177 | 1/177 | 49/177 | +31.1 [20.44, 42.11] |
| OLMo 3 7B | correct_other | 3/25 | 0/25 | 3/25 | +12.0 [0.0, 25.93] |
| Qwen3.6 27B | no_copy | 0/304 | 0/304 | 0/304 | +0.0 [0.0, 0.0] |
| Qwen3.6 27B | correct_other | 0/297 | 0/297 | 0/297 | +0.0 [0.0, 0.0] |
| Gemma 4 31B | no_copy | 0/312 | 0/312 | 0/312 | +0.0 [0.0, 0.0] |
| Gemma 4 31B | correct_other | 0/296 | 0/296 | 0/296 | +0.0 [0.0, 0.0] |

The neutral donor simply mentions the same city. A neutral donor that works as well as a different question supports a city or country signal. It cannot uniquely identify the reasoning step the model took.

## Intermediate swaps

For example, a city implies Brazil and the model predicts Portuguese. If we exchange Brazil and Mexico at selected sites, does Spanish become its top answer? A site is a layer and a token index. Each candidate concept has a vector obtained by applying the transpose of that layer’s map to its vocabulary row and normalizing. Let A have these two columns and let A+ denote the pseudoinverse. The intervention at strength s uses

```
clean_pair = A+ @ clean_state
desired    = s * reverse(clean_pair)
edited     = live_state + A @ (desired - A+ @ live_state)
```

This distinction matters after the first edit because upstream changes can already have modified the live state. The projection is joint, so the two directions can be correlated. We skip near-parallel directions.

Dense uses every mapped layer and every noninitial token. Current edits the last token in layers whose Prefix readout reached the original concept's top ten. For Earlier we decompose that concept's score before the final normalization, holding the observed attention and RMS scales fixed. Each head credits positive earlier writes. For each group of heads we take their strongest positions first, break ties by readout rank and slot order, skip position zero and deduplicate. A credited head at block j and source p identifies the input residual to block j, the output of block j−1 at p. Shuffled chooses random earlier positions in the same layers with exactly the same counts. Every eligible prompt stays in the denominator, even with no sites. This is a labeled intervention after blind detection.

### Fixed strength 2

The new 432 inputs come from the added geographic set. They contain many repeated facts. The labels column counts distinct source concepts within the eligible cohort. Sites is the mean number of earlier hidden states edited.

| Model | Set | Eligible | Labels | Dense | Current | Earlier | Shuffled | Sites | Earlier minus shuffled (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| OLMo 3 7B | swap_original | 25/90 | 21 | 4/25 | 2/25 | 1/25 | 1/25 | 31.72 | +0.0 [0.0, 0.0] |
| OLMo 3 7B | swap_more | 201/432 | 38 | 135/201 | 72/201 | 9/201 | 4/201 | 33.48 | +2.5 [0.0, 5.03] |
| Qwen3.6 27B | swap_original | 67/90 | 54 | 28/67 | 17/67 | 31/67 | 27/67 | 43.54 | +6.0 [1.37, 12.5] |
| Qwen3.6 27B | swap_more | 336/432 | 48 | 242/336 | 245/336 | 326/336 | 304/336 | 43.41 | +6.5 [2.83, 10.82] |
| Gemma 4 31B | swap_original | 56/90 | 48 | 2/56 | 0/56 | 16/56 | 7/56 | 46.86 | +16.1 [7.27, 25.93] |
| Gemma 4 31B | swap_more | 366/432 | 52 | 28/366 | 1/366 | 249/366 | 91/366 | 49.91 | +43.2 [34.74, 52.03] |

The fixed scale illustrates a mechanism. It may be a poor scale for another method. The PDF and swaps.csv show the original strength grid and the extra diagnostic at 8 separately. On the new OLMo trials dense edits lead. On Qwen a high fraction of shuffled edits already work. Gemma shows a larger positional effect at strength 2, but dense edits perform better at strength 1 than at 2. Different edit magnitudes and numbers of sites confound a direct ranking.

On the separate role intervention we transplant a donor's attention contribution during the event clause, before the question appears. The donor changes one animal. To pass, the model must give the replacement for the changed role and keep its answer for the other role. The same intervention is tested on both questions. OLMo and Qwen had no pairs with all four clean answers top one. Gemma had eligible pairs and the selected edits did not yield a successful selective change. The restricted evaluation uses three names and is a diagnostic. These trials do not establish a causal representation of the full sentence.

## Arithmetic and suppression

We kept the 55 released expressions unchanged and annotated them with competing values and operations. A multi-token value without a usable form or an ambiguous foil can reduce the comparable set. Symbol and number-word variants come from the lens evaluation code. Some digit strings occupy more than one token. Count a top-ten value with no worse rank than its foil as a win. Report stricter wins alongside. The switch controls use parentheses to change the correct intermediate, sometimes preserving the final answer. Arithmetic calibration is additional to the J++ fit and disjoint from these scored prompts.

For suppression, compare instructions to focus on or avoid a topic. Both explicitly mention the same topic. We also tested a neutral mention and no topic. The model receives the same continuation token for token. At each copied position we check whether any accepted topic member is in the top ten in the second half of the model. The per-prompt fraction is averaged over 22 topics crossed with 20 sentences. This uses one wording per condition.

The ablation projects away a topic subspace between roughly 25% and 44% depth, at copied positions only. A comparison removes an equally large unrelated subspace. The matched-depth analysis uses the first selected head in each shared block and one J++ list at the same block.

| Model | Method | Lists | Focus | Avoid | Mention | None | Gap in pp [95%] | Ablation in pp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| OLMo 3 7B | J++ | 9 | 4.2% | 0.7% | 1.8% | 0.3% | +3.5 [1.93, 5.08] | -0.4 |
| OLMo 3 7B | Prefix | 9 | 23.9% | 12.5% | 14.9% | 1.8% | +11.4 [6.47, 16.71] | -1.6 |
| Qwen3.6 27B | J++ | 7 | 15.8% | 3.4% | 4.4% | 0.6% | +12.5 [10.86, 13.97] | -0.6 |
| Qwen3.6 27B | Prefix | 7 | 21.0% | 10.2% | 10.3% | 2.4% | +10.8 [8.08, 13.63] | -1.0 |
| Gemma 4 31B | J++ | 20 | 7.4% | 4.7% | 4.2% | 1.0% | +2.7 [1.63, 3.88] | -2.6 |
| Gemma 4 31B | Prefix | 20 | 10.0% | 7.1% | 7.1% | 1.9% | +2.9 [1.85, 4.01] | -2.7 |

### Arithmetic controls

For each model, the hit column counts top-ten appearances of the correct intermediate value. Only examples where the foil can also be scored enter the comparison. A tied best rank across two different lists counts as a win under the requested rule. Strict removes those ties. The last columns require two successful decisions on an expression pair, with parentheses selecting a different intermediate but the answer held fixed. For example, (10 + 5) + 7 and 10 + (5 + 7) both equal 22. The needed intermediate changes from 15 to 12.

| Model | Reader | Hit | Win incl. ties | Strict win | Same answer, ties | Same answer, strict |
| --- | --- | --- | --- | --- | --- | --- |
| OLMo 3 7B | J++ | 43/55 | 38/55 | 37/55 | 7/40 | 6/40 |
| OLMo 3 7B | Prefix | 50/55 | 39/55 | 29/55 | 12/40 | 3/40 |
| Qwen3.6 27B | J++ | 45/54 | 33/52 | 31/52 | 4/13 | 4/13 |
| Qwen3.6 27B | Prefix | 53/54 | 37/52 | 18/52 | 6/13 | 1/13 |
| Gemma 4 31B | J++ | 48/54 | 40/52 | 36/52 | 4/13 | 3/13 |
| Gemma 4 31B | Prefix | 46/54 | 37/52 | 30/52 | 5/13 | 1/13 |

On all three models the strict win count drops with Prefix Lens. Better candidate coverage can coexist with worse discrimination of the two numbers. The distinction is even clearer on same-answer pairs. The same procedure for operations and for changed answers is in arithmetic.csv.

## Which part of the sentence is missing?

Two clues provide two names. A later classifier chooses the action and which of those names plays which role. The following columns count misses on the 112 new-country prompts. Missing takes precedence over misranking, followed by a wrong action and then a wrong role. We also count how often the first country's name appears in the second list. That presence is descriptive and can accompany a correct retelling.

| Reader | First in top ten | Second in top ten | First appears in second | Missing | Misranked | Action error | Order error | Exact |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| OLMo 3 7B / J++ | 90 | 34 | 22 | 86 | 0 | 0 | 0 | 26 |
| OLMo 3 7B / Prefix | 112 | 86 | 68 | 26 | 10 | 0 | 0 | 76 |
| Qwen3.6 27B / J++ | 112 | 90 | 10 | 22 | 2 | 0 | 0 | 88 |
| Qwen3.6 27B / Prefix | 112 | 88 | 10 | 24 | 4 | 0 | 0 | 84 |
| Gemma 4 31B / J++ | 112 | 108 | 32 | 4 | 12 | 0 | 0 | 96 |
| Gemma 4 31B / Prefix | 112 | 112 | 26 | 0 | 4 | 0 | 0 | 108 |

## Does the actor survive a change of voice?

A reader could take the first ordinal in the final clause to be the actor. This rule is perfect on the original wording. To challenge it we introduced 12 new countries and their capitals, in 66 pairs. Each of 132 interactions appears in both directions. The active and passive prompts describe the same 264 ordered facts. A further set of 264 prompts uses a second passive wording. The mixed training arm adds passive versions of the original 264 training events for the action and role classifiers only. The new wording is excluded from all fits.

In one case the first delegation comes from Nairobi and the second from Accra. “The first will provide financial backing to the second” becomes “The second will be given financial backing by the first.” The held paraphrase uses “The second will be provided with financial support by the first.” All three should give “Kenya will fund Ghana.”

### Correct actor regardless of the names and action

| Reader | Active | Passive | Paraphrase | Active, mixed fit | Passive, mixed fit | Paraphrase, mixed fit |
| --- | --- | --- | --- | --- | --- | --- |
| OLMo 3 7B / J++ | 264/264 | 0/264 | 0/264 | 264/264 | 264/264 | 264/264 |
| OLMo 3 7B / Prefix | 264/264 | 0/264 | 0/264 | 264/264 | 264/264 | 264/264 |
| OLMo 3 7B / final | 264/264 | 21/264 | 35/264 | 264/264 | 264/264 | 253/264 |
| Qwen3.6 27B / J++ | 264/264 | 0/264 | 0/264 | 264/264 | 264/264 | 264/264 |
| Qwen3.6 27B / Prefix | 264/264 | 0/264 | 0/264 | 264/264 | 264/264 | 264/264 |
| Qwen3.6 27B / final | 262/264 | 42/264 | 41/264 | 244/264 | 244/264 | 202/264 |
| Gemma 4 31B / J++ | 263/264 | 2/264 | 1/264 | 263/264 | 264/264 | 226/264 |
| Gemma 4 31B / Prefix | 264/264 | 0/264 | 0/264 | 261/264 | 264/264 | 243/264 |
| Gemma 4 31B / final | 260/264 | 13/264 | 15/264 | 186/264 | 197/264 | 201/264 |
| Prompt / text | 264/264 | 0/264 | 0/264 | 264/264 | 264/264 | 264/264 |

The text classifier gets the same examples and labels as the linear role classifiers and uses only word sequences of length one to three. It predicts the action and actor slot. It has no machinery for geographic facts. The final baseline uses only the final hidden states at the same boundaries.

### Complete retelling on the new passive wording

All columns use the mixed fit. Raw commits to the top word per slot. The original filter uses the first two distinct countries found in the two top-ten lists. In the subtraction arm we project the second pooled vector onto the first, subtract that projection, renormalize and apply the same filter. In the closed variant the scores are cosine similarities to all 252 country and territory embeddings. Multi-token names use the normalized mean of the output rows. We maximize the sum across distinct candidate pairs. Each variant is evaluated separately. Both ways requires both sentences of a reversal pair to be decoded exactly using the original filter.

| Reader | Raw | Filtered | Subtraction | Closed list | Both ways | Both names | Verb |
| --- | --- | --- | --- | --- | --- | --- | --- |
| OLMo 3 7B / J++ | 31/264 | 105/264 | 117/264 | 119/264 | 48/132 | 144/264 | 189/264 |
| OLMo 3 7B / Prefix | 34/264 | 163/264 | 180/264 | 172/264 | 80/132 | 212/264 | 198/264 |
| OLMo 3 7B / final | 2/264 | 55/264 | 91/264 | 85/264 | 24/132 | 76/264 | 194/264 |
| Qwen3.6 27B / J++ | 2/264 | 230/264 | 224/264 | 256/264 | 115/132 | 230/264 | 264/264 |
| Qwen3.6 27B / Prefix | 10/264 | 194/264 | 200/264 | 200/264 | 97/132 | 194/264 | 264/264 |
| Qwen3.6 27B / final | 0/264 | 139/264 | 177/264 | 155/264 | 49/132 | 180/264 | 263/264 |
| Gemma 4 31B / J++ | 62/264 | 171/264 | 172/264 | 194/264 | 69/132 | 206/264 | 256/264 |
| Gemma 4 31B / Prefix | 26/264 | 167/264 | 197/264 | 175/264 | 75/132 | 210/264 | 228/264 |
| Gemma 4 31B / final | 13/264 | 117/264 | 169/264 | 132/264 | 39/132 | 178/264 | 230/264 |

The geographic clues, known positions and four action classes constrain the task substantially. A failure after rewording limits the claim to the constructions tested. A success would still be compatible with a trained classifier learning surface structure.

## Reversing a whole event before either question appears

This is a separate causal test. The two actors have the same clues. The intervention donor exchanges only “first” and “second” in the action. We use the first of two randomly chosen actions for each of the 66 country pairs. Two questions ask for the countries of the actor and recipient. A success in a direction changes both model answers to the reversed event's countries. Every arm leaves the questions untouched. The prompt pair and exact questions are included in each raw flip record.

The open test requires all four baseline answers to be correct at rank one. In the two-name test, the right country must strictly outrank the other country for all four baseline answers, even if unrelated words rank above both. We apply the same rule after editing. A tie between these two names does not establish a change. The trials count directions, with two directions per eligible pair. A dash marks absence of an eligible pair.

| Model | Test | Trials | Whole | Early order | Early other | Early period | Late order | Late period | Heads | Random |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| OLMo 3 7B | Open | 0 | — | — | — | — | — | — | — | — |
| OLMo 3 7B | Two names | 10 | 10 | 5 | 0 | 0 | 0 | 0 | 0 | 0 |
| Qwen3.6 27B | Open | 24 | 23 | 16 | 0 | 0 | 0 | 0 | 0 | 0 |
| Qwen3.6 27B | Two names | 132 | 132 | 132 | 0 | 0 | 0 | 0 | 0 | 0 |
| Gemma 4 31B | Open | 60 | 58 | 57 | 0 | 0 | 0 | 0 | 0 | 0 |
| Gemma 4 31B | Two names | 116 | 116 | 116 | 0 | 0 | 0 | 0 | 0 | 0 |

Whole exchanges the residuals of the full action clause after block one. Early exchanges use the block output at a quarter of network depth. Late exchanges use three quarters. Order uses only the changed words. Other uses the same number of unchanged positions, excluding the last period. Heads adds the full clean attention difference before the output projection at all selected heads across the event. Random matches the number of heads in each layer and scales the change to match its norm. The head experiment includes the current position’s value. Each event arm leaves the city clues intact. These interventions test whether the role information has a causal effect on the model's next answer. They cannot establish a verbatim thought.

The edits are evaluated with the same downstream questions in both directions. The apparent role reversal from exchanging words early may reflect rewriting the visible order cues. It is a positive control for sensitivity to linguistic order. The effect of editing the final period and selected heads tests a stronger localization hypothesis. The zeros for an empty test cohort are never used as rates.

### When the lens succeeds, do the same heads control the answer?

For the same 66 active events, we joined the held-out retellings to the causal results by prompt. We first require a clean model response and correct Prefix Lens decoding of both original event directions. We use the active-only role fit with the ordinary top-ten country filter. The table counts how many directions then switch **both** the actor and the recipient under each intervention. Empty cohorts have no rate. This subset is diagnostic and does not replace the full comparison.

| Model | Test | Directions | Early order | Period | Heads | Random |
| --- | --- | --- | --- | --- | --- | --- |
| OLMo 3 7B | Open | 0 | — | — | — | — |
| OLMo 3 7B | Two names | 10 | 5 | 0 | 0 | 0 |
| Qwen3.6 27B | Open | 24 | 16 | 0 | 0 | 0 |
| Qwen3.6 27B | Two names | 98 | 98 | 0 | 0 | 0 |
| Gemma 4 31B | Open | 56 | 53 | 0 | 0 | 0 |
| Gemma 4 31B | Two names | 94 | 94 | 0 | 0 | 0 |

Exchanging the visible order cue in the early residual stream can have a large causal effect. The fixed heads that supply useful information to a decoder need not independently carry all the role information used by the model. A null result for this intervention leaves open redundancy, alternative pathways and timing.

### A worked example of removing overlap

One prompt reads “In a fictional exchange, the first delegation comes from Nairobi. The second comes from Beijing. The second will be provided with financial support by the first.” The intended sentence is **Kenya will fund China.** The two countries are never named in the input.

Let a and b denote the first and second pooled, unit-length clue vectors. We keep the first vector fixed. Before either vocabulary projection we can change the second vector using

```
b_new = normalize(b - dot(a, b) * a)
```

This removes the part of b parallel to a. The rule has no fitted scale. It assumes information shared with the first clue can interfere with reading the second. It can also remove useful shared features, especially if both clues refer to the same entity. The current evaluation always requires different entities. It uses two noun projections either way.

On OLMo the second list starts with “kenya”, “african” and “nairobi”. The distinct-country filter reaches Ghana at rank 9. China is absent. After subtraction, “chinese” and “china” occupy the first two ranks, and the decoder picks China. Gemma changes its guess from Uganda to China on this event. This example was selected for illustration after evaluating the full set. The viewer reproduces the predictions for both role directions.

### Error analysis for the passive paraphrases

The table separates exact recovery from changes in which events are solved. We compare subtracting the component shared with the first clue against the ordinary Prefix reader. The interval resamples whole country pairs. The final column is the smallest and largest gap when each of the 12 countries, together with all of its pairs, is omitted in turn. This diagnostic requires no refitting.

| Reader | Trials | Subtract | Standard | Recovered | Lost | Delta pp [95%] | Omit one (pp) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| OLMo 3 7B | 264 | 180 | 163 | 21 | 4 | +6.4 [1.52, 11.36] | +3.6 to +8.6 |
| Qwen3.6 27B | 264 | 200 | 194 | 18 | 12 | +2.3 [-4.55, 9.09] | +0.0 to +5.5 |
| Gemma 4 31B | 264 | 197 | 167 | 30 | 0 | +11.4 [5.68, 17.42] | +7.7 to +13.6 |

On OLMo, the mixed Prefix role classifier got the actor right for all 264 new passive paraphrases. It recognized just one of the 64 cases phrased as ‘given assistance’ as help. It often predicted fund. All four actions have only one new paraphrase apiece, so this is evidence about particular wording. The full action confusion matrices are in voice_actions.csv.

### How stable is the Gemma comparison?

The native and V100 runs are **separate fits**. They use different numerical paths, different correctness-filtered splits and different frozen head banks. The country tasks use identical test prompts. Calibration and hardware effects cannot be separated in this comparison.

| Backend | Test | J++ | Prefix | Raw Prefix | Gap pp [95%] |
| --- | --- | --- | --- | --- | --- |
| native | held_cities | 242/264 | 250/264 | 14/264 | +3.0 [-3.79, 10.61] |
| native | held_countries | 96/112 | 106/112 | 6/112 | +8.9 [-1.79, 21.43] |
| volta | held_cities | 242/264 | 234/264 | 12/264 | -3.0 [-9.85, 3.79] |
| volta | held_countries | 96/112 | 108/112 | 2/112 | +10.7 [0.0, 23.21] |

The small difference on new cities reverses sign between fits. On new countries the filtered Prefix count is higher in both. On the V100 run, raw J++ recovered 20 of 112 complete sentences and raw Prefix recovered two. The filtered comparison answers a materially different question. Country membership helps the decoder reject adjectives and related places. Interpret a country-filtered result as evidence about access to candidates.

## Reproducibility and limitations

OLMo 3 7B Instruct, Qwen3.6 27B and Gemma 4 31B have 31, 63 and 59 intermediate maps here. The main comparisons use native BF16 for OLMo and V100 for Qwen and Gemma. The delegation, voice and event reversal tests use V100 for all three models. Both methods share every forward pass and have equal projection counts within a test. Some heads share a layer. The number of distinct states, extra supervision and runtime can differ.

There were 28 Slurm allocations including retries, totaling 43.27 allocated GPU hours. No jobs were left running. The first native Qwen readout attempt reached its time limit while loading. A later native job completed its missing readouts and swap trials. The first native Gemma worker had a CUDA initialization failure. The first V100 Gemma calibration encountered a singleton task with no within-task negative. A two-card Qwen worker exhausted one card during vocabulary expansion. The affected stages were rerun with the documented corrections. The V100 implementation upcasts unsupported operations to FP32 and rounds back to BF16. The OLMo native run exactly reproduced archived hit decisions. V100 hit agreement with the archive was 99.65% on OLMo and 99.81% on Qwen for each method. Individual ranks are less stable. The native and V100 Gemma correctness filters selected 243 evaluation prompts each, with 236 in common. The independent fits used 99 and 98 interaction examples respectively. The additional singleton poem contributed to head ordering only. No held-out poem survived the correctness filter, so the reported released-task macro for Gemma averages four tasks.

Tests on synthetic templates cannot establish spontaneous verbal thought. A city dictionary and an action parser would be strong non-neural alternatives. A decisive next experiment would hold both the wording and the semantic domain out, compare with a text-only retrieval baseline, and require that changing the inferred agent alters only the agent answer. Use a fresh test set before making a general claim.

### File guide

- allocations.csv lists all Slurm workers and how interrupted steps were recovered. Allocation time includes loading and setup.
- readouts.csv and common_cases.csv contain concept retrieval. matched_depth.csv measures how deep the representations must be.
- countries.csv, country_gaps.csv and country_sentences.csv give constrained country results and individual predictions. delegations.csv and delegation_predictions.csv give raw and prior variations.
- sentences.csv, word_controls.csv, factor.csv, open_words.csv and decoded.csv cover the animal tests. animals.csv and animal_sentences.csv include the independent dictionary check.
- distractors.csv and rank_support.csv give paired preference metrics. arithmetic.csv includes both the value and operation.
- swaps.csv, swap_trials.csv and swap_deltas.csv contain strength sweeps and per-intervention results. donor.csv and cross_donor.csv use attention transfers. role_swap.csv and role_trials.csv test changing only one implied animal.
- suppression.csv, instruction_effects.csv and same_depth.csv summarize the controlled copy experiments. The post band in suppression.csv is the second half, and its late band is the final quarter.
- voice.csv and voice_trials.csv score the passive transfer test. voice_roles.csv gives unconstrained actor and action accuracies. sentence_errors.csv attributes the country errors.
- event_edits.csv and event_trials.csv contain the country-role reversal interventions. decoding_and_edits.csv separates trials where both event directions were decoded correctly by each reader. voice_deltas.csv and voice_actions.csv show errors within the new passive sentences.
- numerics.csv and hardware_coverage.csv check backend overlap and rank sensitivity.

### Attribution

The original evaluation inputs and map tools come from [J++](https://github.com/safety-research/jpp_lens/tree/d7efc0de372e20589e899188c0cfe8434acc63ec) and [Anthropic's Jacobian Lens](https://github.com/anthropics/jacobian-lens). The additional model is [Gemma 4 31B](https://huggingface.co/google/gemma-4-31B). The new geographic tasks use [GeoNames](https://www.geonames.org/about.html) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) with name normalization and original templates. The animal check uses [Princeton WordNet 3.0](https://wordnet.princeton.edu/documentation/lexnames5wn). The experiment and data archives include source notices.
