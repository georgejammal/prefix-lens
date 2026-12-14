"""Make a compact report from the validated per-model summaries."""

from report_lenses import HERE, OUT, load, TASKS
import csv

D = OUT / HERE.name
NAMES = {
    "jpp": "J++ (all layers)",
    "base": "Original head mix",
    "priorMLP": "Original mix with MLP term",
    "context": "Contextual Residual",
    "binding": "Binding alone",
    "binding_skip": "Residual Binding",
    "implicit": "Implicit Concept",
}


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def summarize(models):
    out = [
        "# Can prefix attention reveal an unspoken intermediate concept?",
        "",
        "Each method independently produces up to 64 lists without knowing the target. The 100-projection cap applies to the entire inference procedure for each method. No additional vocabulary projections select heads. The 31- and 63-list results reuse the beginning of the frozen order. No row combines successes from separate methods.",
        "",
        "We score a concept if any list ranks an accepted token in the top ten. We average concepts within prompts, prompts within tasks, and the five tasks with equal weight. The test prompts were excluded from fitting these readers but have been used repeatedly for exploratory analysis. The paired 95% intervals use 10,000 within-task prompt resamples. They do not account for choosing among several methods.",
        "",
    ]
    for model in models:
        path = D / model
        audit = load(path / "audit.json")
        n = 31 if model == "olmo" else 63
        title = "OLMo 3 7B Instruct" if model == "olmo" else "Qwen3.6-27B"
        scores = read(path / "general.csv")
        controls = read(path / "controls.csv")
        meta = load(path / "manifest.json")
        cfg = load(path / "fit.json")

        def rec(k, s="full", b=None):
            b = b or (n if k == "jpp" else 64)
            return next(
                row
                for row in scores
                if row["subset"] == s
                and row["reader"] == k
                and int(row["projections"]) == b
            )

        def pct(x):
            return f"{float(x):.2f}"

        def dif(r, k):
            return f"{float(r[k + '_diff']):+.2f} [{float(r[k + '_lo']):+.2f}, {float(r[k + '_hi']):+.2f}]"

        baseline = rec("jpp")
        out.extend(
            [
                f"## {title}",
                "",
                f"{baseline['prompts']} prompts cover {baseline['targets']} targets. Changes are percentage points with paired 95% intervals.",
                "",
                f"| Method | 7 lists, % | {n} lists, % | 64 lists, % | Change vs J++ | Change vs 64-head mix |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        keys = [k for k in NAMES if k in cfg["projections"] or k == "priorMLP"]
        for k in keys:
            row = rec(k)
            a = pct(rec(k, b=n)["macro"]) if k != "priorMLP" else "—"
            b = pct(row["macro"]) if k != "jpp" else "—"
            d = dif(row, "jpp") if k != "jpp" else "—"
            e = dif(row, "base") if k not in ("jpp", "base") else "—"
            seven = pct(rec(k, b=7)["macro"]) if k != "priorMLP" else "—"
            method = "J++" if k == "jpp" else NAMES[k]
            out.append(f"| {method} | {seven} | {a} | {b} | {d} | {e} |")
        out += [
            "",
            f"The 64 selected heads span {len(set(j for j, h in meta['heads']))} layers. The seven-list comparison uses the first seven selected heads from {len(set(j for j, h in meta['heads'][:7]))} layers and the standard seven equally spaced J++ layers. No reader was refitted for this cutoff. Changes compare the 64-list readers against all-layer J++ or the 64-head mix. The historical MLP result uses saved ranks on these same prompts.",
            "",
            "### Recall@10 by task (%)",
            "",
            "| Method | Multihop | Multilingual | Typo | Association | Poetry |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for k in keys:
            out.append(
                "| "
                + NAMES[k]
                + " | "
                + " | ".join(pct(rec(k)[t]) for t in TASKS)
                + " |"
            )
        out += [
            "",
            "### Unseen targets",
            "",
            "The first check excludes targets with an accepted token ID in the visible prefix. The second also excludes target IDs or names used as calibration labels or decoys for any reader. These checks cannot rule out all other surface clues.",
            "",
            f"| Method | Absent from prefix ({rec('jpp', 'absent')['targets']} targets), % | Also unseen in calibration ({rec('jpp', 'unseen')['targets']} targets), % |",
            "|---|---:|---:|",
        ]
        for k in keys:
            out.append(
                f"| {NAMES[k]} | {pct(rec(k, 'absent')['macro'])} | {pct(rec(k, 'unseen')['macro'])} |"
            )
        out += [
            "",
            "### Arithmetic and matched controls",
            "",
            "We take the best rank for each number across the same frozen lists. A win requires the correct number to rank in the top ten and at least as high as the alternative. Ranks 2 and 7, or 2 and 2, both count as wins. Ranks 11 and 11 do not. The tie count is included in the win total. The pair columns require a win in both directions. Parentheses give the number of those wins that involved a tie in at least one direction. The released Recall@10 column ignores the alternative. Comparisons use prompts where both numbers have accepted single-token forms.",
            "",
            "| Method | Released Recall@10 | Top-ten wins | Of which both in top ten | Ties in top ten | Different answers, pair wins | Same answer, pair wins |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]

        def count(r, f, total):
            return r[f] + "/" + r[total]

        def pair_result(row):
            tied = int(row["switched_in10"]) - int(row["strict_switched_in10"])
            return count(row, "switched_in10", "pairs") + f" ({tied})"

        def take(k, group, t="arithmetic", budget=None):
            return next(
                r
                for r in controls
                if r["task"] == t
                and r["split"] == group
                and r["arm"] == f"{k}-{budget or (n if k == 'jpp' else 64)}"
                and r["kind"] != "literal"
            )

        for k in cfg["projections"]:
            a = take(k, "official")
            b = take(k, "contrast")
            c = take(k, "same_test")
            out.append(
                "| "
                + NAMES[k]
                + " | "
                + " | ".join(
                    [
                        count(a, "hit", "total"),
                        count(a, "win10", "both_scorable"),
                        a["win_both10"],
                        a["tie10"],
                        pair_result(b),
                        pair_result(c),
                    ]
                )
                + " |"
            )
        out += [
            "",
            f"With the same {n} projections as J++, the released top-ten wins were "
            + ", ".join(
                NAMES[k]
                + " "
                + count(take(k, "official", budget=n), "win10", "both_scorable")
                for k in cfg["projections"]
            )
            + ".",
        ]
        if model == "qwen":
            out += [
                "",
                "Qwen splits multidigit numbers into digits. We kept only whole single-token forms accepted by the J++ arithmetic synonym table. For paired tests we retained complete pairs with scoreable, invisible targets and alternatives in both prompts. The denominators differ from OLMo.",
            ]
        out += [
            "",
            "The same-answer arithmetic controls move parentheses while preserving the operands and correct result. Some models may exploit associativity without computing a particular intermediate. A separate geography check holds the continent fixed and varies the country. There are only four city pairs in two phrasings each.",
            "",
            "| Geography | Both directions, ties included | Both in top ten, ties included |",
            "|---|---:|---:|",
        ]
        for k in cfg["projections"]:
            a = take(k, "same_test", "geography")
            out.append(
                "| "
                + NAMES[k]
                + " | "
                + count(a, "switched", "pairs")
                + " | "
                + pair_result(a)
                + " |"
            )
        out += [
            "",
            "### Checks",
            "",
            f"- The calibration split contained {len(meta['sets']['dev'])} benchmark prompts and {len(meta['sets']['fit'])} separate arithmetic prompts for Binding. Implicit Concept used {len(meta['sets']['same_fit']) // 2} same-answer pairs. The prefix readers used the original development-selected heads.",
            f"- WikiText provided a mean for {audit['with_means']:,} of {audit['prefix_tokens']:,} visible earlier token occurrences. An unseen token keeps its original value.",
            f"- The smallest cosine similarity between reconstructed and observed attention outputs across general test prompts was {audit['minimum_cosine']:.6f}.",
            "",
        ]
        rows = read(path / "target_ranks.csv")
        for k, b, prior in [("jpp", n, "priorJPP"), ("base", 64, "priorBase")]:
            a, p = f"{k}-{b}", f"{prior}-{b}"
            diffs = sum(x[a] != x[p] for x in rows)
            flips = sum((int(x[a]) <= 10) != (int(x[p]) <= 10) for x in rows)
            out.append(
                f"- {NAMES[k]} had {diffs} best ranks that differed from the archived run. {flips} targets changed top-ten hit status."
            )
        out += [
            "",
            f"[All scores]({model}/general.csv) · [Target ranks]({model}/target_ranks.csv) · [Controls]({model}/controls.csv) · [Control ranks]({model}/control_ranks.csv)",
            "",
        ]
    out += [
        "## How to interpret the comparison",
        "",
        "The transfer rule was specified before OLMo scoring. We advanced each new 64-list reader with a gain of at least ten points over all-layer J++ and a positive lower bound on its paired interval. The previous head mix already cleared that bar on OLMo. Its comparison with each new reader isolates the additional benefit.",
        "",
        "The controls test whether a reader distinguishes nearby alternatives. A successful readout alone does not establish that the model used that intermediate to produce its final answer.",
        "",
        "[Algorithms and evaluation protocol](../../work/tri-lens-v1/README.md)",
    ]
    (D / "RESULTS.md").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    summarize([name for name in ["olmo", "qwen"] if (D / name / "audit.json").exists()])
