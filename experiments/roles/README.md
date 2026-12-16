# Attention and implicit roles

[Study report](../../results/roles/Role-Attention.pdf) · [15 figures](../../results/roles/figures) · [Summary tables](../../results/roles/tables) · [Study protocol and follow-ups](protocol.md)

## What the probes predict

Two fictional delegations are introduced through their cities. The country names never appear in the model input. For each model we run the event alone, then two independent continuations asking for the source or the recipient. The probe at the event period cannot see either question.

[The first test](stimuli.py) changes the actor, city order and grammatical voice. It uses 224 development events and 528 test events, with disjoint cities, countries and verbs across the split. A word-trigram classifier achieves 100% on the test events. [The harder test](transfer.py) therefore keeps the subject fixed and changes the verb. The first delegation can lend a laptop to the second or borrow it from the second. These 528 new events reuse the 66 held-out pairs. Neither test is an independent replication of the other.

The [collector](measure.py) reconstructs final-query softmax rows at every standard attention layer. It sums probabilities over both annotated city spans and checks the projected attention output against the native projection. It preserves full token rows for the first pair. It also saves both countries’ scores from the all-layer J++ and frozen Prefix lists. Each country gets the highest score among its accepted single-token forms.

The single-head diagnostic chooses one head and its sign on development examples. The multifeature probe uses the difference in city attention divided by their combined mass. It selects 31, 63 or 59 heads on development using the absolute mean change under a role swap. It then fits a standardized linear ridge classifier. The country-score probes use one logit difference per list and the same classifier. Equal feature counts do not equalize the head search or the information available.

![Matched source reversals before either question](../../results/roles/figures/12-verb-reversals.png)

A positive change can leave both scores on the same side of zero. On Qwen, the attention score shifted correctly on all 264 reversals and chose the right city in both versions on 107. The corresponding Prefix country-score counts were 187 and 40. [All paired counts](../../results/roles/tables/reversal-counts.csv) are separated by predicate family.

## Recovering a country

The first diagnostic tests the role of an annotated city. [The country assignment experiment](binding.py) instead gives two alphabetized country options and withholds the mapping to the two cities. It estimates which city corresponds to the first option from the differences in Prefix scores. Another classifier estimates the source city from relative attention. Multiplying the signed outputs selects a country. The additional controls use the same alignment model with unordered country scores, trigrams or permuted attention. Two wrong intermediate decisions can yield a correct final prediction.

![Country assignment with the correct city correspondence hidden](../../results/roles/figures/11-country-binding.png)

## Causal intervention

[The OLMo intervention](causal.py) uses the opposite verb as a donor for the division of attention between cities. It preserves total city attention, within-city token proportions and the recipient's value vectors at the edited site. The eight role heads move the mean country logit gap by +0.354 toward the donor across 1,056 questions. They reverse 42 of 706 initially correct preferences, versus one reversal for a layer-matched random set. Requiring a margin above 0.25 before and after yields 11 reversals in 673 eligible questions. Both preferences reversed in zero of 186 initially correct events.

![OLMo attention intervention](../../results/roles/figures/08-olmo-causality.png)

## Reproduction

For [CPU replay](../README.md), run `python experiments/replay.py roles`. The [verification](verify.py) checks IDs, absence of country tokens, output reconstruction, head selection, independent least-squares predictions and the 9,504 OLMo rows. [Paired verification](check_binding.py) reconstructs the country results from the predictions. All 93 CSVs and the vector figures are generated under `runs/roles/outputs/role-attention-v1`. The published tables are the subset used for direct inspection. Intervals resample 66 country pairs 10,000 times. The pairs share countries and wording.

For new GPU measurements follow the [Slurm setup](../README.md). The first two stages can run independently. The commands below are allocation examples for OLMo. Supply your cluster's scheduler settings. For Qwen and Gemma the original study used three V100s and 56 GiB of host RAM.

```sh
sbatch --gres=gpu:v100:1 --mem=28G experiments/slurm.sbatch main olmo
sbatch --gres=gpu:v100:1 --mem=28G experiments/slurm.sbatch transfer olmo
# After both OLMo collections finish, run this check with the CPU replay environment.
python runs/gpu/work/role-attention-v1/check_interventions.py
sbatch --gres=gpu:v100:1 --mem=28G experiments/slurm.sbatch intervene olmo
```

[The donor check](check_interventions.py) recomputes the original development-selected head sets and verifies their identity before creating the donor bank. A different fit or numerical runtime can change a selection. Keep any new selection in a separate experiment. The historical controls on page 10 use separate archived inputs and require no new inference.
