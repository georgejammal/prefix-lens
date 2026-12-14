"""Write the experiment report using the audited per-target outputs."""

import json
import pandas as pd
from analyze_all_pairs import DEST


def table(headers, rows):
    def line(items):
        return "| " + " | ".join(str(item).replace("|", r"\|") for item in items) + " |"

    return "\n".join(
        [line(headers), line(["---"] * len(headers)), *(line(row) for row in rows)]
    )


def main():
    scores = pd.read_csv(DEST / "scores.csv")
    changes = pd.read_csv(DEST / "paired-gains.csv")
    targets = pd.read_csv(DEST / "new-targets.csv", keep_default_na=False)
    support = pd.read_csv(DEST / "supporting-pairs.csv", keep_default_na=False)
    gaps = pd.read_csv(DEST / "layer-gaps.csv")
    grids = [
        ("real", "All real layers"),
        ("path5", "Original path, 5"),
        ("all5", "Every pair, 5"),
        ("path_dense", "Original dense path"),
        ("expanded_dense", "Dense path + other pairs at 5"),
    ]
    models = {"qwen": "Qwen3.6-27B", "olmo": "OLMo-3-7B-Instruct"}
    lines = [
        "# J++ readout over every non-adjacent layer pair",
        "All measurements use the earlier seed-0 held-out cohorts and the same decoder, token positions, target spellings and vocabulary filters. Recall is the best rank per target over the evaluated positions, averaged over targets within a prompt, then prompts within a task, then equally across five tasks.",
        "We used the five interior fractions 1/6, 2/6, 3/6, 4/6 and 5/6. Qwen adds 1,829 distinct pairs to the 62 previously sampled pairs (329 prompts, 526 targets). OLMo adds 405 pairs to 30 (227 prompts, 286 targets). Pairs are unordered and differ in depth by at least two blocks. In both experiments all real-layer endpoints remain eligible. The original dense J++ path used 1,000 points per pair on Qwen and 100 on OLMo.",
        "## Macro recall",
        "The five-point comparison holds density per pair fixed. The expanded dense condition keeps the archived dense path and adds the five new readouts per previously unused pair. Both comparisons increase the total number of scoring opportunities.",
    ]
    main = scores.query("task=='macro' and cutoff==20").set_index(["model", "grid"])
    lines[1:1] = [
        f"Using five blends on every non-adjacent pair raised Qwen3.6-27B J++ macro recall@20 from "
        f"{main.loc[('qwen', 'path_dense'), 'recall_pct']:.2f}% on its original dense path to "
        f"**{main.loc[('qwen', 'all5'), 'recall_pct']:.2f}%**. OLMo rose from "
        f"{main.loc[('olmo', 'path_dense'), 'recall_pct']:.2f}% to **{main.loc[('olmo', 'all5'), 'recall_pct']:.2f}%**. "
        "On both models, adding the archived dense path to the five-point all-pairs grid preserved the same top-20 hit set. "
        "Qwen needed 9,518 readout positions on the all-pairs grid, compared with 62,063 on its earlier dense path."
    ]
    rows = []
    for m, label in models.items():
        for grid, title in grids:
            v = scores[
                (scores.model == m) & (scores.grid == grid) & (scores.task == "macro")
            ].set_index("cutoff")
            rows.append(
                [
                    label,
                    title,
                    f"{v.loc[20, 'positions']:,}",
                    *[f"{v.loc[k, 'recall_pct']:.2f}%" for k in (5, 10, 20)],
                    f"{v.loc[20, 'hits']} / {v.loc[20, 'targets']}",
                ]
            )
    lines.append(
        table(
            ["Model", "Grid", "Positions", "R@5", "R@10", "R@20", "Targets in top 20"],
            rows,
        )
    )
    lines += [
        "## Paired gains",
        "For each comparison we resampled held-out prompts within each task, using the same prompt in both conditions (20,000 draws, seed 0). Intervals are pointwise and condition on these grids and previously studied cohorts.",
    ]
    rows = []
    for v in changes.itertuples(index=False):
        rows.append(
            [
                models[v.model],
                "All pairs vs path at 5"
                if v.after == "all5"
                else "Expanded vs prior dense",
                v.cutoff,
                f"{v.gain_pp:+.2f}",
                f"[{v.lo95_pp:+.2f}, {v.hi95_pp:+.2f}]",
                v.new_targets,
                v.new_items,
            ]
        )
    lines.append(
        table(
            [
                "Model",
                "Comparison",
                "Cutoff",
                "Gain (pp)",
                "95% paired interval (pp)",
                "New targets",
                "New prompts",
            ],
            rows,
        )
    )
    lines += ["## Which tasks changed at recall@20"]
    rows = []
    for m, label in models.items():
        s = scores[
            (scores.model == m) & (scores.cutoff == 20) & (scores.task != "macro")
        ]
        for task, vs in s.groupby("task"):
            v = vs.set_index("grid")
            rows.append(
                [
                    label,
                    task,
                    *[
                        f"{v.loc[g, 'recall_pct']:.2f}%"
                        for g in ["path5", "all5", "path_dense", "expanded_dense"]
                    ],
                    v.loc["expanded_dense", "hits"] - v.loc["path_dense", "hits"],
                ]
            )
    lines.append(
        table(
            [
                "Model",
                "Task",
                "Path at 5",
                "All pairs at 5",
                "Prior dense",
                "Expanded dense",
                "New over dense",
            ],
            rows,
        )
    )
    lines += [
        "## Targets recovered beyond the previous dense result",
        "These targets missed the previous dense path and entered the top 20 on at least one new pair. The displayed pair attains the best new rank. For ties we show the lexicographically first pair and the first tied fraction. The weight multiplies the higher-numbered layer. The support count includes every newly tested pair that reached the top 20 for that target.",
    ]
    rows = []
    for r in (
        targets.query("comparison=='expanded_dense' and cutoff==20")
        .sort_values(["model", "task", "item", "intermediate"])
        .itertuples(index=False)
    ):
        rows.append(
            [
                models[r.model],
                r.task,
                r.item,
                r.intermediate,
                f"{r.lower_layer}–{r.upper_layer}",
                r.gap,
                f"{r.upper_layer_sixths}/6",
                r.new_rank,
                r.supporting_pairs,
            ]
        )
    lines.append(
        table(
            [
                "Model",
                "Task",
                "Prompt ID",
                "Target",
                "Layers",
                "Gap",
                "Weight",
                "Best rank",
                "Supporting pairs",
            ],
            rows,
        )
        if rows
        else "Neither model added a target at recall@20 beyond its previous dense score."
    )
    lines += [
        "## Layer distances",
        "Each row describes previously unused pairs and targets that those pairs recovered beyond the original dense result at recall@20. A target can appear in multiple distance bands. New-target hits per pair counts each target at most once for a given layer pair, across all five fractions. It adjusts for how many pairs lie in each band. The same targets also informed these descriptive comparisons.",
    ]
    rows = []
    for m, label in models.items():
        valid = support.query(
            "model==@m and cutoff==20 and comparison=='expanded_dense'"
        )
        counts = gaps.query("model==@m and cutoff==20 and comparison=='expanded_dense'")
        for lo, hi in [(2, 8), (9, 16), (17, 30), (31, 62)]:
            c = counts[counts.gap.between(lo, hi)]
            if c.empty:
                continue
            v = valid[valid.gap.between(lo, hi)]
            n = c.tested_pairs.sum()
            rows.append(
                [
                    label,
                    f"{lo}–{min(hi, int(counts.gap.max()))}",
                    n,
                    len(v.drop_duplicates(["task", "item", "intermediate"])),
                    len(v),
                    f"{len(v) / n:.3f}",
                ]
            )
    lines.append(
        table(
            [
                "Model",
                "Gap",
                "New pairs tested",
                "Distinct new targets",
                "Pair–target hits",
                "Hits per pair",
            ],
            rows,
        )
    )
    lines += [
        "## Checks and data",
        "Each worker replayed the real-layer and original five-point results before scoring new pairs. Every target’s hit or miss agreed at recall@5, @10 and @20. The later analysis verified the target manifest hashes, enumerated every eligible pair exactly once, checked the five ranks per target and pair, and preserved every previous hit when merging the grids. The wider search is a best-across-positions readout and gives no rule for choosing a single prediction on an unseen prompt.",
        "[Per-task scores](scores.csv) · [Paired intervals](paired-gains.csv) · [Target ranks](target-ranks.csv) · [New targets at each cutoff](new-targets.csv) · [Every supporting pair](supporting-pairs.csv) · [Exact gap counts](layer-gaps.csv) · [Scoring code](../../work/nonadjacent-dense/all_pairs.py) · [Analysis](../../work/nonadjacent-dense/analyze_all_pairs.py)",
    ]
    (DEST / "results.md").write_text("\n\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
