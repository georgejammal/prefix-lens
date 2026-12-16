"""Build the paired formatting report. Requires complete native model records."""

import json
import re
import sys
from pathlib import Path
from statistics import mean

from compare import (
    LENSES,
    MODELS,
    OLD,
    READERS,
    TASKS,
    D,
    cohorts,
    gemma_overlap,
    grades_summary,
    js,
    load_model,
    parity,
    sensitivity,
)

NAME = {"qwen": "Qwen3.6-27B", "gemma": "Gemma 4 31B", "olmo": "OLMo 3 7B Instruct"}
SHORT = {"qwen": "Qwen", "olmo": "OLMo", "gemma": "Gemma"}
TASK = {
    "multihop": "Multihop",
    "multilingual": "Multilingual",
    "order-ops": "Arithmetic",
    "typo": "Typo",
    "association": "Association",
    "poetry": "Poetry",
}
GRADED = ("poetry", "multihop", "multilingual", "order-ops")


def pc(n, d):
    return f"{n / d:.2%}" if d else "—"


def recall(rows, key):
    if not rows:
        return "—"
    return f"{mean(x[key] for x in rows):.2%}"


def table(header, rows):
    return "\n".join(
        [
            "| " + " | ".join(header) + " |",
            "| " + " | ".join("---" for _ in header) + " |",
        ]
        + ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    )


def report(models):
    story = []

    def para(s):
        story.append(s)

    def tab(h, r):
        para(table(h, r))

    def taskrows(kind, task):
        return [r for r in models[kind] if r["task"] == task]

    def pairs():
        for t in GRADED:
            for kind in MODELS:
                yield t, kind, taskrows(kind, t)

    para("# What one trailing space changes")
    changes = []
    for k in MODELS:
        affected = [r for r in models[k] if r["space"] and r["task"] != "order-ops"]
        assert len(affected) == 199
        changes.append(sum(r["raw_grade"] != r["trim_grade"] for r in affected))
    para(
        f"**All three models were sensitive to one final space.** Of the 199 space-ending prompts in the main benchmark, removing it changed the pass decision for {changes[0]} on OLMo, {changes[1]} on Qwen and {changes[2]} on Gemma. These counts include gains and losses. Arithmetic is separate."
    )
    para(
        "Only Gemma frequently began answers with HTML emphasis tags. Its response could contain the correct answer immediately after the tag and still fail. Across all three models the next-token check agreed with both native inference paths on all 1,821 inputs tested. The evidence points to the prompt boundary and first-token grading rule. This check does not establish equivalence on later decoding steps."
    )
    para(
        "On each model’s fixed five-task set, the native Prefix Lens fit retained its overall Recall@10 lead in both formats. Gemma poetry alone is sensitive to the fit. The two saved fits reverse the ranking on the same poems. Keep the released scores and these exploratory checks separate."
    )
    para("## What we changed")
    para(
        "Each run uses the same raw completion format, frozen lens parameters, token masks, and prompt order in both conditions. We remove one final ASCII space when present. No chat template is applied. The input is unchanged on 297 of the 551 items per model, including every typo and association prompt. These repeated conditions share one computation."
    )
    para(
        "The correctness filter asks what the model predicts next. Recall@10 asks whether a lens recovers an intermediate concept. A change in the first measure can change the set of examples used for the second."
    )
    para("## Which completions pass the J++ filter?")
    para(
        "The model must put the expected answer or one of its leading subwords first. The grader ignores leading whitespace inside the predicted token and rejects a token consisting only of whitespace. The table includes the entire source set before excluding development cases. Arithmetic uses this check as a diagnostic only."
    )
    gdata = []
    for task, kind, rows in pairs():
        g = grades_summary(rows)
        gdata.append(
            [
                TASK[task],
                SHORT[kind],
                g["total"],
                g["raw"],
                g["trim"],
                g["gained"],
                g["lost"],
                g["changed_first"],
            ]
        )
    tab(
        [
            "Task",
            "Model",
            "Prompts",
            "Original pass",
            "Trimmed pass",
            "New passes",
            "New failures",
            "Changed first token",
        ],
        gdata,
    )
    para("## Poetry")
    para(
        "A poem ends in an unfinished line. The expected answer is its missing rhyme. On 97 of 98 items the prompt ends in a space. All three tokenizers encode that final space separately. When they tokenize the completed line, that same space attaches to the first part of the rhyme. The remaining poem ends in a hyphen."
    )
    intro = []
    for k in MODELS:
        rows = taskrows(k, "poetry")
        g = grades_summary(rows)
        tag_ok = sum(
            x["raw_pred"] in ("<em>", "<b>", "<i>", "<strong>") and x["raw_html_exact"]
            for x in rows
        )
        intro.append(
            [
                SHORT[k],
                g["raw_emphasis"],
                tag_ok,
                g["raw_word"],
                g["raw_allow_emphasis"],
                g["trim_word"],
            ]
        )
    tab(
        [
            "Model",
            "Tag first",
            "Right rhyme after tag",
            "First whole word, original",
            "Allow one tag, original",
            "First whole word, trimmed",
        ],
        intro,
    )
    para(
        "The whole-word diagnostic checks the beginning of a greedy continuation of up to three tokens. It is case sensitive. The optional formatting rule ignores just one opening tag from `em`, `strong`, `b` or `i`. We developed this diagnostic after seeing the Gemma outputs. A valid alternative rhyme still fails if it differs from the benchmark word."
    )
    para("### Does the model also insert markup on other tasks?")
    markup = []
    for task, kind, rows in pairs():
        g = grades_summary(rows)
        if g["raw_emphasis"] or g["trim_emphasis"]:
            markup.append(
                [
                    SHORT[kind],
                    TASK[task],
                    len(rows),
                    g["raw_emphasis"],
                    sum(
                        r["raw_html_exact"]
                        and r["raw_pred"] in ("<em>", "<b>", "<strong>", "<i>")
                        for r in rows
                    ),
                    g["trim_emphasis"],
                ]
            )
    tab(
        [
            "Model",
            "Task",
            "Prompts",
            "Tag first, original",
            "Expected answer after tag",
            "Tag first, trimmed",
        ],
        markup,
    )
    para(
        "Only rows with at least one of the four tags as the first token are shown. A tag hides the following word from the first-token grader even when that word is correct. Other failures reflect different predictions."
    )
    examples = [
        ("olmo", "couplet-stone-bone"),
        ("qwen", "couplet-throne-alone"),
        ("gemma", "couplet-breath-death"),
        ("gemma", "amazon-language"),
        ("qwen", "spider-legs"),
    ]
    sample = []
    for kind, item in examples:
        r = next(r for r in models[kind] if r["item"] == item)
        values = [
            "`" + json.dumps(r[key], ensure_ascii=False).replace("|", "\\|") + "`"
            for key in ("raw_pred", "raw_gen_text", "trim_pred", "trim_gen_text")
        ]
        sample.append([SHORT[kind], item, r["target"]] + values)
    tab(
        [
            "Model",
            "Prompt ID",
            "Expected",
            "First token",
            "Original continuation",
            "Trimmed first token",
            "Trimmed continuation",
        ],
        sample,
    )
    para(
        "Quoted strings preserve whitespace. The continuation includes the first token. On numeric prompts, two continuations can show the same digits but receive different grades when the first token is a space."
    )
    para("### Recall@10 on eligible poems")
    pdata = []
    for k in MODELS:
        c = cohorts(taskrows(k, "poetry"))
        for cond in ["raw", "trim", "all"]:
            keep = c[cond]
            pdata.append(
                [
                    SHORT[k],
                    {
                        "raw": "Original filter",
                        "trim": "Trimmed filter",
                        "all": "No correctness filter",
                    }[cond],
                    len(keep),
                ]
                + [
                    f"{sum(r['raw_' + lens] for r in keep)}/{len(keep)} ({recall(keep, 'raw_' + lens)})"
                    if keep
                    else "—"
                    for lens in LENSES
                ]
            )
    tab(["Model", "Cohort", "Test poems", "J++", "Prefix Lens"], pdata)
    para(
        "The lens reads the newline at the end of the first line. All 294 model–poem pairs had identical input IDs through that point. We reused the same ranks for both formats. Only the eligibility filter can change a poetry score. The original development cases remain excluded, including the single Gemma fitting poem."
    )
    # The earlier report quoted the independent V100 result in the prose. Check
    # the original rank records for the two fits before explaining the difference.
    archives = [
        js(folder / "gemma" / "poetry_unfiltered.json")
        for folder in (OLD, OLD.parent / "implicit-v1-volta")
    ]
    assert all(len(rows) == 97 for rows in archives)
    assert {r["item"] for r in archives[0]} == {r["item"] for r in archives[1]}
    hist = [
        [sum(min(r["methods"][lens][0]) <= 10 for r in rows) for lens in LENSES]
        for rows in archives
    ]
    para("### Does the Gemma result hold for both saved fits?")
    trimmed_ids = {r["item"] for r in cohorts(taskrows("gemma", "poetry"))["trim"]}
    archived_rows = []
    for idx, records in enumerate(archives):
        matched = [r for r in records if r["item"] in trimmed_ids]
        assert len(matched) == len(trimmed_ids)
        alternate = [
            sum(min(r["methods"][lens][0]) <= 10 for r in matched) for lens in LENSES
        ]
        archived_rows.append(
            [
                ["Native BF16", "V100"][idx],
                *[f"{h}/97" for h in hist[idx]],
                *[f"{h}/{len(matched)}" for h in alternate],
            ]
        )
    tab(
        [
            "Saved fit",
            "J++ unfiltered",
            "Prefix unfiltered",
            "J++ matched",
            "Prefix matched",
        ],
        archived_rows,
    )
    selections = [
        set(map(tuple, js(folder / "gemma" / "heads.json")[:59]))
        for folder in (OLD, OLD.parent / "implicit-v1-volta")
    ]
    assert all(len(s) == 59 for s in selections)
    overlap = len(selections[0] & selections[1])
    para(
        f"We applied the same list of poems passing the new native trimmed filter to both archives. Both omit the same development poem. These rows use previously saved first-line ranks. There was no new V100 inference. The direction of the gain changes even on identical poems. The two Prefix Lens fits share {overlap} of 59 selected heads. Both the fitted parameters and the numerical implementation differ, so this comparison cannot attribute the difference to hardware alone."
    )
    para(
        "The earlier report used native results for OLMo and V100 results for Qwen and Gemma. This audit uses native BF16 for all three. For example, the archived native Qwen Prefix score was 29/65 on poetry and the V100 score was 28/65. See the [separate backend records](../implicit-report/readouts.csv)."
    )
    para("## How numerical answers differ")
    para(
        "All 254 affected items per model fall into two groups. For 174 word answers, joining the target to the prompt changes the tokenization of the final space. For 80 digit answers, the space stays separate. This breakdown uses the answer for diagnosis only. The two tested formatting rules are independent of the answer."
    )
    numeric = []
    for t in ("multihop", "order-ops"):
        for m in MODELS:
            for is_num in [True, False]:
                sub = [
                    r
                    for r in taskrows(m, t)
                    if r["space"] and r["target"].isdigit() == is_num
                ]
                numeric.append(
                    [SHORT[m], TASK[t], "Digits" if is_num else "Words", len(sub)]
                    + [sum(bool(r[k + "_grade"]) for r in sub) for k in READERS]
                    + [sum(not r["trim_pred"].strip() for r in sub)]
                    + [sum(bool(r[k + "_exact"]) for r in sub) for k in READERS]
                )
    tab(
        [
            "Model",
            "Task",
            "Answer",
            "n",
            "Pass original",
            "Pass trimmed",
            "Whitespace first after trim",
            "Whole original",
            "Whole trimmed",
        ],
        numeric,
    )
    para(
        "A standalone space before a number fails the one-token check even if the following token gives the correct answer. A matching first digit can also pass when later digits are wrong. The whole-answer columns check the expected answer at the beginning of the first three generated tokens after leading whitespace. Long completions can be truncated by this diagnostic."
    )
    para("## What happens to the readouts on identical items?")
    para(
        "This table freezes the exact original test prompt IDs for each model. Both columns for a given lens score the very same items even if a model changes its answer. Each prompt gets the fraction of its intermediate targets found in the top ten on any list. Arithmetic scores the first intermediate number only, on the original scoreable set. The standard five-task average excludes arithmetic."
    )
    fixed = []
    for t in TASKS:
        for k in MODELS:
            keep = cohorts(taskrows(k, t))["archive"]
            fixed.append(
                [SHORT[k], TASK[t], len(keep), sum(x["read_changed"] for x in keep)]
                + [
                    recall(keep, mode + "_" + lens)
                    for lens in LENSES
                    for mode in READERS
                ]
            )
    tab(
        [
            "Model",
            "Task",
            "n",
            "New lens inputs",
            "J++ original",
            "J++ trimmed",
            "Prefix original",
            "Prefix trimmed",
        ],
        fixed,
    )
    para("## When both the cohort and readout change")
    para(
        "This comparison rechecks eligibility in each format first. The two cohorts can differ, so gains combine selection and representation effects. Empty cells have no eligible examples. These are exploratory estimates on the original frozen readers. The development split is fixed and there was no refitting."
    )
    both = []
    for t in ("multihop", "multilingual"):
        for k in MODELS:
            c = cohorts(taskrows(k, t))
            both.append(
                [SHORT[k], TASK[t], len(c["raw"]), len(c["trim"]), len(c["both"])]
                + [
                    recall(c[mode], mode + "_" + lens)
                    for lens in LENSES
                    for mode in READERS
                ]
            )
    tab(
        [
            "Model",
            "Task",
            "Original n",
            "Trimmed n",
            "Both n",
            "J++ original",
            "J++ trimmed",
            "Prefix original",
            "Prefix trimmed",
        ],
        both,
    )
    para("## How stable is the overall comparison?")
    para(
        "Each task gets equal weight. Arithmetic is separate. The archived scores are the previous native results. The replay keeps the archived prompt IDs. The two filter rows recompute eligibility in each format. The fixed set includes all scoreable items outside the original fit, even when the model answers incorrectly. Scores across different task counts are not directly comparable."
    )
    tab(
        ["Model", "Protocol", "Tasks", "Prompts", "J++", "Prefix Lens", "Gain (pp)"],
        [
            [
                SHORT[k],
                r["protocol"],
                r["tasks"],
                r["n"],
                f"{r['jpp']:.2f}%",
                f"{r['prefix']:.2f}%",
                f"{r['gain_pp']:+.2f}",
            ]
            for k in MODELS
            for r in sensitivity(models[k])
        ],
    )
    para("## Validation against native inference")
    configuration = []
    for k in MODELS:
        info = js(D / k / "settings.json")
        cases = js(D / f"{k}-inputs.json")
        configuration.append(
            [
                NAME[k],
                info["layers"],
                "Yes" if info["template_available"] else "No",
                "Yes" if info["applied_template"] else "No",
                "`"
                + next(r["begin"] for r in cases if r["task"] == "poetry").replace(
                    "|", "\\|"
                )
                + "`",
                max(r["raw_n"] for r in cases),
            ]
        )
    tab(
        [
            "Checkpoint",
            "Lists per lens",
            "Template available",
            "Applied",
            "Poem starts with",
            "Longest input (tokens)",
        ],
        configuration,
    )
    para(
        "These are raw continuation tasks. Inserting chat roles would move the prompt boundary and change the task. We checked the token sequence and readout position against an independent tokenization and compared the original readout IDs with the saved evaluation files. No prompt reached the 512-token limit."
    )
    checks = [parity(models[k]) for k in MODELS]
    tab(
        [
            "Model",
            "Checks",
            "Native top 1 agrees",
            "Cached generation agrees",
            "Cached grades agree",
            "Exact logits",
            "Archived test n",
            "Changed J++ scores",
            "Changed Prefix scores",
        ],
        [
            [
                SHORT[c["model"]],
                c["distinct_checks"],
                c["native_same"],
                c["generated_same"],
                c["generated_grade_same"],
                c["exact_logits"],
                c["tests"],
                c["changed_jpp"],
                c["changed_prefix"],
            ]
            for c in checks
        ],
    )
    para(
        "For each model we checked 353 original prompts and 254 distinct trimmed variants. We compared the J++ reconstruction of the final logits against the native model forward pass with caching off and the first generated token with caching on. All three checks used the same token IDs. Three generated tokens were recorded where possible. Typo and association have no answer filter and receive lens readouts only."
    )
    overlap = gemma_overlap(models["gemma"])
    device = js(D / "gemma" / "settings.json")["device"]
    para(
        f"Comparing the [earlier Gemma poetry run](../gemma-poetry-audit/REPORT.md) and this run on {device}, {sum(r['top1_exact'] for r in overlap)}/195 first tokens, {sum(r['grade_exact'] for r in overlap)}/195 pass decisions and {sum(r['greedy_exact'] for r in overlap)}/195 short continuations agreed. See [per-input agreement](gemma_overlap.csv)."
    )
    para(
        "Archived scores were produced separately. The paired tests here use the same model instance in each arm. Small numerical differences can change borderline ranks. Archive comparisons count a change in a prompt’s average Recall@10. A separate comparison to the archived eligibility files is in [completion grades](completion_grades.csv)."
    )
    para(
        "The fresh original-format pass flags differed from the saved files on four OLMo, four Qwen and one Gemma prompt across the six tasks. All poetry grades matched. One OLMo and three Gemma prompts changed their archived readout score for one lens. The paired comparisons use the fresh scores on both sides. The cause of the archived differences has not been isolated."
    )
    para(
        "The first Gemma attempt on two L40S GPUs hit a CUDA indexing assertion during cached decoding. A diagnostic retry stalled. We excluded both attempts and completed the comparison on three RTX 3090 GPUs. This does not certify the failed two-card configuration."
    )
    para("## Scope and recommendation")
    para(
        "Keep the exact released format for reproductions. Report paired sensitivity separately. For a new evaluation, fix the formatting before looking at test labels, score the first substantive answer over enough tokens, and also report lens recall on a fixed prompt set. A label-dependent choice of formatting could leak the answer type."
    )
    para(
        "The 29 original swap prompts with a trailing space also appear in multihop. Reported changes here cover ordinary completions. The swap experiment uses a different masked top-rank test and requires its own interventions. The expanded 791-prompt readout set has no final ASCII spaces. No causal or suppression trials were changed."
    )
    para(
        "[Prompt records](per_prompt.csv) · [All recall cohorts](recall.csv) · [Completion checks](completion_grades.csv) · [Decoder agreement](validation.csv) · [Reproduction](../../work/format-audit-v1/README.md)"
    )
    (D / "REPORT.md").write_text("\n\n".join(story) + "\n")


def fill(path, models):
    ordered = {}
    for t in GRADED:
        groups = [{r["item"]: r for r in models[m] if r["task"] == t} for m in MODELS]
        assert all(set(g) == set(groups[0]) for g in groups)
        data = []
        for item, entry in groups[0].items():
            data.append(
                [
                    item,
                    entry["prompt"],
                    entry["target"],
                    [
                        [
                            [
                                int(g[item][k + "_grade"]),
                                g[item][k + "_gen_text"],
                                g[item][k + "_pred"],
                            ]
                            for k in READERS
                        ]
                        for g in groups
                    ],
                ]
            )
        ordered[t] = data
    assert sum(map(len, ordered.values())) == 353
    body = (
        json.dumps(ordered, ensure_ascii=False, separators=(",", ":"))
        .replace("<", "\\u003c")
        .replace("\\n", "\\u000a")
        .replace('\\"', "\\u0022")
    )
    orig = path.read_text()
    result, n = re.subn(
        r"(?<=data-evidence>).*?(?=</script>)", lambda _: body, orig, flags=re.DOTALL
    )
    assert n == 1 and len(result.encode()) < 1000000
    path.write_text(result)


if __name__ == "__main__":
    models = {m: load_model(m) for m in MODELS}
    report(models)
    if len(sys.argv) > 1:
        fill(Path(sys.argv[1]), models)
