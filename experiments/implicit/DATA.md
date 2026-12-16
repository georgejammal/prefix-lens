# Implicit concept and sentence prompts

This is an exploratory extension of the readout and intermediate-swap experiments, separate from the [released J++ benchmarks](https://github.com/safety-research/jpp_lens/tree/d7efc0de372e20589e899188c0cfe8434acc63ec/data/jlens). The prompts are English except for the multilingual section. Files use UTF-8 JSON. Do not add overlapping sets together as independent observations.

| File | Contents | Unit for evaluation |
|---|---|---|
| extra.json | 433 multihop, 200 association and 158 multilingual prompts | One prompt, grouped by intermediate country or state, association concept, or English antonym pair |
| hops.json | The same 433 geographic items with city IDs and answers. 432 have reciprocal counterfactuals. | 216 reciprocal pairs plus one unpaired prompt |
| distractors.json | Two named cities and a cue selecting the first or second stop | 216 pairs with the same cities and the opposite selector |
| sentences.json | 432 calibration prompts, 360 unseen role combinations, 360 unseen combinations with new clues and predicates | 36 training noun pairs and 30 held-out noun pairs |
| transfer.json | 360 fresh prompts and 360 with changed referring expressions | The same 30 held-out noun pairs and two further tests, created after examining the initial wording test |
| novel.json | 264 role prompts with 12 new animals | 66 pairs with two actions and both directions |
| reserve.json | 264 more prompts with 12 further animals | Same design. Locked before testing the animal-class prior |
| roleswap.json | 144 pairs with separate agent and patient questions | A donor changes only one implied animal. Each record supplies the two frames, a common event clause and both question suffixes |
| delegations.json | 264 training prompts and three 264-prompt tests | Retell the fictional interaction between two delegations using the countries implied by their cities |
| held.json | 264 prompts with new cities and 112 with eight further countries | Evaluation after fixing a dictionary-based top-ten filter |
| voice.json | 792 prompts from 12 further countries, paired by role, wording and voice | 66 country pairs with two events each. The same event is described in active voice and two passive constructions |
| countries.json | Full list of 252 country and territory names, keyed by code | Fixed external vocabulary used only for the constrained evaluation |
| animals.json | 5,934 one-word animal lemmas | WordNet 3.0 noun.animal entries with alphabetic ASCII spellings, lowercased and deduplicated |

## Protocol

Where supplied, use only the prompt field as model input. For roleswap, concatenate one frame, the common tail and one question. For swaps, the two concept labels define the intervention after blind inference. Do not feed the target, answer, pair, partner prompt, labels, record order or IDs to a blind reader. Decode at the final position. For the separate factorized sentence reader also decode at the full stop after each clue, using only the prefix ending there.

**Multihop.** The city suggests a country or US state. That bridge supports a language or capital answer. Geography repeats a small number of relations. A large prompt count does not imply that all facts or labels are independent. We dropped five exact matches to previous prompt text. Other items can test the same fact using another template. The US state questions are intended to use the indicated city and state. Some place names have other referents. Single-answer language labels simplify regional variation.

**Association.** Each of 100 concepts has two original, short vignettes. The intended word is absent from both. Other descriptions can reasonably evoke synonyms. A miss under exact token grading need not imply that the model failed to recognize the situation.

**Multilingual.** The prompts ask for an opposite in Spanish, French, German or Italian. Targets are the language, the relation and the two English concepts. The French long/short pair was omitted because its spelling reveals an English target. The item score is the fraction of the accepted concepts recovered. Both directions share a group.

**Swaps.** The model must rank the original answer first on the unmodified prompt. The source and replacement concepts and both answers need distinct, usable whole-token forms. Each counterfactual changes the bridge and expected answer. The donor experiment additionally requires the model to answer the other prompt correctly. Keep these cohorts separate.

**Sentence reconstruction.** Each pair reverses the agent and patient while keeping the words and event type fixed. All test pairs are unseen in both orders during fitting. The same 12 nouns and six verbs occur throughout. The output is a fixed English frame with three predicted content words. Score each word, the complete ordered triple, and whether both reversals succeed. An unordered set of hits cannot resolve who did what. The final verb and role probes use supervision. Any claim about open-ended or verbatim private sentences would require a broader evaluation.

The initial new-pairs split reuses wording and is easy for a surface trigram model. New wording changes the clues and verb paraphrases. The fresh and syntax splits share a third set of clue and verb paraphrases. The latter replaces ordinal references with former/latter. New wording was inspected before designing the factorized decoder. Treat those results as exploratory.

**New vocabulary.** The first 12 animal labels train an open noun decoder. The novel split was inspected before adding the class prior and the reserve split. Each split introduces 12 animals never used in sentence training. The verb inventory and style of clues stay fixed. Exact match requires lowercased, whitespace-trimmed single tokens in the right order. Top-ten coverage requires both noun slots to contain the right word and the top verb to be right. It can still miss at rank one.

**Role interventions.** Read the first question as the agent question and the second as the patient question. Index zero in changed_role means agent. For example, change the description of a duck to that of a lion while keeping the same dog and action. A selective edit should change the answer to one question and preserve the other. Both directions of a pair reuse the same words for the event. None of the noun labels is needed to choose the intervention.

**Delegations.** The label names each delegation by its home country as shorthand for this fictional exercise. A delegation from a particular city represents that country's team. The task does not describe real international events. The cities test replaces the training cities. The countries test has new countries. The syntax test uses those same new countries and changes references and action paraphrases. The latter two tests can share a city pair. Novelty is relative to the sentence fit, with no claim of novelty to the pretrained model or the underlying readout calibration.

**Locked transfer.** After seeing OLMo errors on the first country task, we fixed a simple decoder. Keep the first listed country in each already-computed top ten, in clause order. The second must be distinct. If no option remains, abstain and count the item as wrong. This uses the complete GeoNames country and territory list, with lowercasing only. Each role gets one final guess. The 264 new-city prompts use different cities within the 12 evaluation countries. The remaining 112 use eight countries absent from the preceding delegation task. The new cities can appear in other tasks. Treat the 66 and 28 country pairs as repeated units.

**Voice and role assignment.** The active construction names the actor before the recipient in the last clause. The passive construction reverses this order without changing the event. The paraphrase uses another passive wording for each action. Within each construction, both event directions appear. The new capital names come from the GeoNames country metadata. One action and role classifier sees the original 264 active training prompts. The other sees those same events and their passive rewordings generated by make_voice.py. Neither sees the last passive formulation during fitting. Noun supervision is identical throughout. The three constructions and two directions belonging to one event are correlated. The country pairing and word selection are exploratory.

## Provenance

Geographic names and IDs were checked against [GeoNames](https://www.geonames.org/about.html), accessed through [geonamescache 3.0.0](https://pypi.org/project/geonamescache/3.0.0/). GeoNames data are shared under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This extract selects cities, normalizes some names and adds task templates, answer labels and pairings. Country language and state capital labels were curated for this experiment. The remaining prompts are constructed research examples. They have not been independently human-rated or screened for pretraining overlap.


The animal vocabulary is an extract from [WordNet 3.0](https://wordnet.princeton.edu/documentation/lexnames5wn) using the noun.animal class, distributed with the accompanying WordNet-LICENSE.txt. It tests the country selection rule on a second domain, after we examined the unconstrained results. Names with multiple senses are retained. Only the output vocabulary is filtered.
