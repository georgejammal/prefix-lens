"""Build the research note entirely from saved results."""

from audit import OUT
from metrics import write
import csv

MODELS = ["qwen", "olmo"]
TASKS = ["association", "multihop", "multilingual", "poetry", "typo"]
TITLES = ["Association", "Multihop", "Multilingual", "Poetry", "Typo"]
FOCUS = {
    "Seven current layers": "jpp.seven.plain",
    "All current layers": "jpp.current.plain",
    "Prefix search, unchanged top tens": "jpp.final.strict",
    "Logit Lens, seven current layers": "logit.seven.plain",
    "Logit Lens, all current layers": "logit.current.plain",
    "Logit Lens, prefix search": "logit.final.strict",
    "Untrained filters": "learned.init.plain",
    "Learned filters, residual gate": "learned.residual.plain",
    "Learned filters, native gate": "learned.native.plain",
    "Learned filters, context and deduplication": "learned.learnedcue.native.context_word",
    "Seven current layers, no repeated IDs": "jpp.seven.unique",
    "All current layers, no repeated IDs": "jpp.current.unique",
    "Selected prefix, no repeated IDs": "jpp.final.conditional",
    "Seven with one context score": "jpp.centroid.seven",
    "Native attention with one context score": "jpp.centroid.native",
    "Same-layer lookback, raw": "jpp.simple.time.raw",
    "Same-layer lookback with context": "jpp.simple.time.context",
    "Same-layer lookback with context and spelling": "jpp.blend.time.full",
    "Seven with the same context and spelling": "jpp.blend.seven.full",
    "Seven with learned ranking": "jpp.fusion.seven.learned",
    "Full learned ranker": "jpp.ranker.form_word",
    "Logit Lens with context and spelling": "logit.blend.time.full",
    "Logit Lens with learned ranking": "logit.ranker.form_word",
    "Logit Lens, same-layer balanced ranking": "logit.fusion.time.balanced",
    "Logit Lens, earlier singles with calibrated ranking": "logit.fusion.single.chosen",
    "Hidden temporal innovation": "jpp.innovation.time",
    "Hidden graph innovation": "jpp.innovation.graph",
    "Hidden depth innovation": "jpp.innovation.depth",
}


def data(m, file):
    with open(OUT / m / (file + ".csv")) as f:
        return list(csv.DictReader(f))


def make_table(headers, rows):
    return "\n".join(
        ["| " + " | ".join(headers) + " |", "|:---|" + "---:|" * (len(headers) - 1)]
        + ["| " + " | ".join(map(str, row)) + " |" for row in rows]
    )


def f(n):
    return f"{float(n):.2f}"


def main():
    scores = {}
    specific = {}
    pair = {}
    unknown = {}
    matched = {}
    detail = []
    for m in MODELS:
        allrows = data(m, "scores")
        scores[m] = {
            (r["method"], r["task"], int(r["list_cap"])): r
            for r in allrows
            if r["subset"] == "all"
        }
        specific[m] = {r["method"]: r for r in data(m, "specificity")}
        pair[m] = {(r["method"], r["reference"]): r for r in data(m, "paired")}
        unknown[m] = {
            r["method"]: r
            for r in data(m, "unseen-targets")
            if r["subset"] == "no_fit_or_visible_form"
        }
        matched[m] = {
            (r["method"], r["control"]): r for r in data(m, "equal-opportunity")
        }
        for r in allrows:
            if r["subset"] == "all" and r["method"] in FOCUS.values():
                detail.append(r)
    write(OUT / "selected-results.csv", detail)

    def item(m, k, t="macro", b=100):
        return scores[m][k, t, b]

    def score(m, k, t="macro", b=100):
        return f(item(m, k, t, b)["recall10"])

    def compare(keys):
        return make_table(
            ["Method", "Qwen %", "OLMo %", "Max projections Q / O", "Max lists Q / O"],
            [
                [title]
                + [score(m, k) for m in MODELS]
                + [
                    " / ".join(item(m, k)[col] for m in MODELS)
                    for col in ["max_policy_readouts", "max_lists"]
                ]
                for title, k in keys
            ],
        )

    def choice(*ids):
        return [list(FOCUS.items())[j] for j in ids]

    def gains(items, match=False):
        source = matched if match else pair

        def ci(m, k, r):
            line = source[m][k, r]
            return f"{float(line['delta_pp']):+.2f} [{f(line['lo'])}, {f(line['hi'])}]"

        return make_table(
            [
                "Paired difference in percentage points",
                "Qwen [95% CI]",
                "OLMo [95% CI]",
            ],
            [[title, ci("qwen", k, r), ci("olmo", k, r)] for title, k, r in items],
        )

    note = []
    a = note.append
    a("# Prefix Lens under a fixed readout budget")
    a("**Two-hour study · 11 December 2026 · Qwen3.6-27B and OLMo-3-7B-Instruct**")
    a(
        "The question is whether earlier token positions and layer mixtures recover concepts without giving the reader a target. Each reader emits one shared set of predictions for every concept in a prompt. It receives only the visible prefix. The task, answer and alternative answers are unavailable at inference."
    )
    a(
        "**Main finding.** In the preselected comparison, searching the prefix with unchanged top-ten lists reached **81.63% on Qwen and 71.27% on OLMo**. Even against a seven-state control allowed the same number of distinct vocabulary guesses, the gains were **5.69 and 9.29 percentage points**. The 85% threshold was reached on Qwen only with broader retrieval. OLMo came close. Decodability alone does not establish that a concept caused the answer."
    )
    a("![Readout comparison](readout-comparison.png)")
    a(
        "**One method across both models.** Same-layer lookback with a context score reached **90.80% / 82.63%**. Adding the learned spelling cue reached **92.89% / 84.09%**. The more involved learned ranker led on Qwen at **93.24%** and scored **80.49%** on OLMo. All three use the broader retrieval rule. The matched seven-state learned ranker scored 90.43% / 72.57%. The paired differences were +2.81 and +7.92 percentage points."
    )
    a(
        "These are retrospective comparisons across 457 recorded policies and controls per model. Many are repeated settings or ablations. Selecting the largest score on each model gives an optimistic estimate. Section 2 reports the original calibration-selected comparison, and Section 4 shows the stronger controls."
    )
    a("## 1. How the evaluation works")
    a(
        "For each target, the grader accepts any of its benchmark token IDs in any returned list. It averages binary hits over targets within each prompt, over prompts within each task, then equally across five tasks. Consequently dividing pooled hits by the total number of targets gives a different number. We use the archived J++ exclusion mask and the original accepted forms throughout. A separate vocabulary grouping rule affects candidate selection only. No scoring aliases are added."
    )
    a(
        make_table(
            [
                "Model",
                "Fitting prompts",
                "Evaluation prompts",
                "Targets",
                "Available depths",
                "Attention blocks used",
            ],
            [
                ["Qwen3.6-27B", 80, 329, 526, 63, 16],
                ["OLMo-3-7B-Instruct", 54, 227, 286, 31, 31],
            ],
        )
    )
    a(
        "The fitting prompts are the labeled J++ readout calibration split. The Jacobian maps are already frozen. No fitting prompt key appears in its own model’s evaluation set. The two cohorts differ, and some evaluation items for one model belong to the other model’s fitting split. We keep every fit model-specific. The common evaluation subset contains 185 prompts with 225 targets. The original benchmark has been explored in earlier work, and later experiments here were also inspired by earlier held-out results. These are development findings. Confirmation needs new prompts."
    )
    a(
        "A readout is a full vocabulary projection. The budget applies separately to each algorithm on each prompt. Every method has at most 200 projections and at most 100 lists of ten. Dot products between hidden states, reductions, grouping and transformations of cached scores cost computation too. The projection counts do not measure wall-clock speed. We did not benchmark live generation latency. The archived model states end at the designated readout position, including only the first line for a poem."
    )
    a("## 2. Unchanged top-ten lists")
    a(compare(choice(0, 1, 2, 3, 4, 5, 6, 7, 8)))
    a(
        "All readers start with seven evenly spaced current-token depths. On this cohort the reproduced J++ hits agree on every target with the prior stored baseline. The strict search proposes 200 hidden vectors and keeps the first seven followed by the lists that cover the most additional token IDs. List contents stay intact. Each state is RMS-normalized after its layer map, or directly for Logit Lens. Mixtures are normalized again before the native final gain and output matrix. Ties favor smaller token IDs."
    )
    a(
        "For Qwen, the calibration winner retains 24 current depths. It samples earlier positions using a mixture of recency and projected value strength, then pairs some with higher current depths via native attention writes. For OLMo the calibration winner spreads single earlier states over the upper part of the network. The winners differ. Neither the scores nor the lists combine the best hits across alternative algorithms."
    )
    a(
        gains(
            [
                (
                    "Prefix minus seven current layers",
                    "jpp.final.strict",
                    "jpp.seven.plain",
                ),
                (
                    "Prefix minus all current layers",
                    "jpp.final.strict",
                    "jpp.current.plain",
                ),
                (
                    "Fixed same-layer lookback minus current-only schedule",
                    "jpp.simple.time.raw",
                    "jpp.simple.current.raw",
                ),
            ]
        )
    )
    a(
        "Intervals use 10,000 stratified paired prompt resamples. Targets within a prompt stay together. They describe sampling uncertainty conditional on a fixed method and exclude the search over settings. The calibrated strict pool gained 99 Qwen targets and 82 OLMo targets over seven current states without losing a baseline hit."
    )
    a("### Where the improvements come from")
    for m in MODELS:
        a("**" + ("Qwen" if m == "qwen" else "OLMo") + "**")
        keys = [
            "jpp.seven.plain",
            "jpp.current.plain",
            "jpp.final.strict",
            "jpp.simple.time.context",
            "jpp.blend.time.full",
            "jpp.ranker.form_word",
        ]
        a(
            make_table(
                [
                    "Task",
                    "Prompts",
                    "Seven",
                    "All current",
                    "Strict prefix",
                    "Lookback + context",
                    "Also spelling",
                    "Learned ranker",
                ],
                [
                    [title, item(m, keys[0], t)["prompts"]]
                    + [score(m, k, t) for k in keys]
                    for t, title in zip(TASKS + ["macro"], TITLES + ["Macro"])
                ],
            )
        )
    a("![Prompt-paired task gains](task-gains.png)")
    a(
        "Poetry shows the largest matched gain from prefix search with the same learned ranker, +9.23 points on Qwen and +17.07 on OLMo. The matched multihop difference is zero because both methods reach the ceiling. The OLMo multihop estimate uses only 12 prompts."
    )
    a("## 3. A compact algorithm that uses both singles and mixtures")
    a(
        "The portable implementation is in `prefix_reader.py` and `ranked_reader.py`. The same-layer version is the simplest cross-model candidate. We recommend keeping the spelling component optional and reporting both settings."
    )
    a("""1. Start with seven current-token lists. Leave them unchanged.
2. For the other 93 readouts, cycle backwards over all earlier positions except the initial token. Spread depths between 20% and 97% of the available range with a golden-ratio step. Alternate a single earlier state with an equal mixture of the earlier and current states at that depth. Normalize each mixture and decode it.
3. Use attention from the current query to the earlier key to weight higher blocks. Pool the projected value magnitudes at those blocks into position weights. Use those weights to average centered, unit-normalized embeddings of visible tokens. Remove each token’s direct self-similarity contribution. Standardize both hidden logits and the resulting vocabulary similarities before adding them.
4. Optionally add a learned score for shared first and last two characters with visible words. Both J++ fitting sets chose an affix weight of 0.45 and zero weight on the other shape features for this variant. The spelling component can directly exploit rhyme.
5. For each of the last 93 lists, return the best ten eligible tokens whose trimmed, case-folded spelling has not already been returned. A plain top-ten version is reported separately. The grouped version can return close to 1,000 different vocabulary IDs.""")
    a(
        "On J++, Qwen selected input embeddings, value weights and a context scale of 0.25. OLMo selected output embeddings, square-root value weights and a scale of 2.0. These were chosen on the calibration set using the joint schedule and then held fixed for the ablations. The same-layer and joint schedules share this context computation. In the joint version, the partner is an attention-weighted mean of higher current depths."
    )
    a(
        make_table(
            [
                "Schedule",
                "Raw Qwen",
                "Raw OLMo",
                "Context + dedup Qwen",
                "Context + dedup OLMo",
            ],
            [
                [title]
                + [
                    score(m, "jpp.simple." + k + "." + rule)
                    for rule in ["raw", "context"]
                    for m in MODELS
                ]
                for title, k in [
                    ("Current singles", "current"),
                    ("Current layer mixtures", "layer"),
                    ("Earlier singles", "single"),
                    ("Same-layer time mixtures", "time"),
                    ("Time and upper-layer mixtures", "joint"),
                ]
            ],
        )
    )
    a(
        "The current-state controls still use the same visible-prefix cue for the context columns. Replacing earlier hidden states also changes what the lens sees, while leaving the lexical cue fixed. Mixtures do not consistently beat singles. In the raw OLMo column, earlier singles lead this fixed-schedule ablation."
    )
    a("## 4. Broader retrieval and matched controls")
    a(compare(choice(10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 9)))
    a(
        "The strongest learned ranker starts with 24 current states, then uses 76 earlier anchors, including 19 singles and 57 mixtures. Attention from the current query to an earlier key weights the higher-layer partners. A 31-feature regularized linear model summarizes evidence by depth and token location, input and output embedding similarities, vocabulary-vector norms, word characteristics and shared affixes. It uses four-fold out-of-fold training predictions to choose a score scale and refits on all fitting prompts. Each model and lens selected 0.65 for the word-deduplicated version. There is no intercept keyed to a word, task or example. The model does use surface evidence."
    )
    a(
        "The seven-state learned control substitutes repeated current vectors for the hidden bank while retaining the same lexical features, trained weights and grouping policy. For the context and spelling control, the seven current states cycle with exactly the same per-slot lexical terms. These are substantially stronger controls than vanilla J++ when evaluating a broad retrieval rule."
    )
    a(
        gains(
            [
                (
                    "Learned ranker minus seven with the same ranker",
                    "jpp.fusion.joint.learned",
                    "jpp.fusion.seven.learned",
                ),
                (
                    "Lookback with spelling minus matched seven",
                    "jpp.blend.time.full",
                    "jpp.blend.seven.full",
                ),
                (
                    "Native plus one context score minus matched seven",
                    "jpp.centroid.native",
                    "jpp.centroid.seven",
                ),
                (
                    "Same-layer plus context minus current plus context",
                    "jpp.simple.time.context",
                    "jpp.simple.current.context",
                ),
            ]
        )
    )
    a(
        "The extra spelling score raised poetry hits from 54 to 60 of 65 on Qwen and 31 to 34 of 41 on OLMo. It added one association hit on Qwen, with no net gain on the other tasks. The lookup uses only the visible words. This is a noncausal textual cue and is weak evidence for a hidden representation."
    )
    a("### What happens with the same number of distinct guesses")
    a(
        "For each prompt, flatten the lists in return order, keep the first occurrence of each vocabulary ID, then truncate both methods to the shorter distinct sequence. The controls cycle through their current-token states and take deeper unseen IDs. The comparison holds candidate count fixed. The number of model projections can differ."
    )
    a(
        gains(
            [
                (
                    "Strict prefix minus seven reading deeper",
                    "jpp.final.strict",
                    "jpp.seven.unique",
                ),
                (
                    "Strict prefix minus all current reading deeper",
                    "jpp.final.strict",
                    "jpp.current.unique",
                ),
            ],
            True,
        )
    )
    a("![Breadth and recall](candidate-breadth.png)")
    a("### Output budget")
    a(
        "These are truncated prefixes of each output. A smaller list cap need not reduce the number of vocabulary projections used to construct the ranking."
    )
    for m in MODELS:
        a("**" + ("Qwen" if m == "qwen" else "OLMo") + "**")
        a(
            make_table(
                [
                    "Method",
                    "7 lists",
                    "20 lists",
                    "50 lists",
                    "100 lists",
                    "Mean distinct IDs at 100",
                ],
                [
                    [name]
                    + [score(m, k, b=n) for n in [7, 20, 50, 100]]
                    + [f(item(m, k)["mean_distinct"])]
                    for name, k in choice(1, 2, 13, 16, 17, 20)
                ],
            )
        )
    a("## 5. Specificity and leakage checks")
    a(
        "For each target, we also looked for it in the outputs of every other prompt in the same task with no shared accepted ID for that target. “Other” is that average coverage. “Preference” is the probability the target appears in an earlier list for its own prompt, giving ties half credit and misses the last rank. This is a diagnostic of specificity. It does not establish causal use."
    )
    for m in MODELS:
        a("**" + ("Qwen" if m == "qwen" else "OLMo") + "**")
        table = []
        for title, k in choice(0, 1, 2, 16, 17, 20):
            r = specific[m][k]
            table.append(
                [title]
                + [
                    f(r[c])
                    for c in [
                        "macro",
                        "same_task_nonmatching",
                        "list_preference",
                        "common_prompts",
                    ]
                ]
                + [f(unknown[m][k]["macro"])]
            )
        a(
            make_table(
                [
                    "Method",
                    "Own %",
                    "Other %",
                    "Preference %",
                    "Shared prompts %",
                    "Unseen forms %",
                ],
                table,
            )
        )
    a(
        "“Unseen forms” removes targets with an accepted spelling in the calibration labels or visible prefix. It leaves 306 targets on Qwen and 243 on OLMo. Checking literal IDs and trimmed, case-folded token strings found four visible target overlaps on Qwen and one on OLMo. None occurred in association or poetry. Subword paraphrases, multi-token reconstructions and semantic cues remain possible."
    )
    a("## 6. Other approaches and scope")
    others = [
        ("Cosine attention", "jpp.recent.plain"),
        ("Uniform upper layers", "jpp.uniform.plain"),
        ("Two-hop graph", "jpp.graph.plain"),
        ("Native attention", "jpp.native.plain"),
        ("Projected native value write", "jpp.route_direct_write.plain"),
        ("Shallow boosted tree", "jpp.tree.tree_plain"),
        ("Same bank without tree", "jpp.tree.control_plain"),
        ("Two-pass hidden edit", "jpp.tangent.residual"),
        ("Online hidden edit", "jpp.pursuit.chosen"),
        ("Depth innovation", "jpp.innovation.depth"),
        ("Graph innovation", "jpp.innovation.graph"),
        ("Temporal innovation", "jpp.innovation.time"),
    ]
    a(
        compare(
            [
                (title, k)
                for title, k in others
                if all((k, "macro", 100) in scores[m] for m in MODELS)
            ]
        )
    )
    a(
        "These are separate explorations. The tree reranks word candidates. The edit methods modify the hidden query using directions of previously covered words, then apply the original head. Graph and temporal innovations act on hidden vectors only. The full tables include additional routing, adaptive exploration, centering, mixture, temperature, lexical and spelling variants. Some controls coincide, so the number of recorded policies is larger than the number of independent algorithms."
    )
    a(
        "For the independent learned readout, eight signed depth filters combine 16 sampled layers from an earlier token and 16 from the current one, with a learned time gate. Training uses prompt folds on the labeled fitting split, a multiple-instance loss and sampled vocabulary negatives. The two versions use residual features alone or add native attention features. Each prompt uses at most 24 earlier positions. No J++ matrix enters this branch."
    )
    a(
        "Native Q, K and V were reconstructed offline from archived block inputs and the pinned model weights. The full-attention paths use the current query and past keys, the original rotary encoding, normalization, grouped heads and model-specific gates. The reverse affinity is an explicitly pre-mask diagnostic. On audited prompts, attention matched the reference eager implementation, and summed per-source value writes had minimum cosine above 0.99998 with the module output. The portable reader can consume the cached quantities directly. The study does not demonstrate free live inference."
    )
    a("### Additional Logit Lens checks")
    a(compare(choice(23, 24)))
    a(
        "Across all exploratory Logit Lens settings, the highest Qwen value was 84.85% and the highest OLMo value was 80.41%. These are different settings. Both combine hidden scores with lexical information and word deduplication. Balanced ranking uses a coefficient of 0.4 on the fitted scores and half the calibrated lexical scale. The earlier-single version fixes the earlier anchor without layer mixing and uses the calibration-selected interpolation."
    )
    a("## 7. Reproduction")
    a(
        "Open `selected-results.csv` for all five tasks at all four output caps. Each model directory includes the full `scores.csv`, `paired.csv`, `equal-opportunity.csv`, `specificity.csv`, `unseen-targets.csv` and `first-hit.csv`. The replay package contains the reader, fitted models, configuration files and per-target hits. Full prompt-level outputs remain in the workspace. The model weights and activation archives are separate."
    )
    a(
        "No method here searches for the gold concept at inference. The calibration set is small, especially OLMo’s two multihop fitting examples. An external test should freeze the reader, budget, lexical rules and benchmark prompts in advance."
    )
    a("### Execution and verification")
    a(
        "All 59 completed Slurm allocations are listed in `slurm-usage.csv` along with four interrupted attempts. Completed GPU workers used one device each, with 51 RTX 3090 allocations and six L40S allocations. Two workers used CPUs. Two vocabulary preprocessing runs were stopped and restarted with a cached vocabulary count. Two Qwen checks stalled on storage on an A5000 node and finished together on a replacement worker. Total GPU allocations including the interruptions were about 4.23 GPU-hours. This is cluster time summed across parallel allocations."
    )
    a(
        "The portable readers were checked on 16 prompts per model, with two lenses and two readout algorithms. Among 64,000 candidate slots per model, the spelling-assisted reader differed from the saved output in four Qwen slots across two prompts on different GPUs. The other tested slots matched. No target-hit decisions changed. Separately, the full learned-ranker control replay produced 82 J++ and 75 Logit Lens slot differences on OLMo. No first-hit position at ten changed. All methods preserved the original first-seven token sets. The archived predictions are authoritative for the reported scores."
    )
    a(
        "The reader kit includes a NumPy-only scorer, the selected prediction tensors and a checksum manifest. The standalone readers take already-captured model states and the effective attention tensors. Their projection budgets include the lexical similarity rows. Model weights, the raw training data and the cluster environment are separate."
    )
    (OUT / "REPORT.md").write_text("\n\n".join(note) + "\n")
    print("Wrote", len(detail), "rows and", len(note), "blocks")


if __name__ == "__main__":
    main()
