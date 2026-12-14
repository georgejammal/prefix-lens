"""Compare all-pairs OLMo J++ grids on exactly the same prompts and targets."""

import numpy as np
from analyze_all_pairs import CUTS, DEST, KEYS
from analyze_ten_points import RESULTS as TEN
from analyze_ten_points import read_grid_ranks, summarize

OUTPUT = DEST / "olmo-density"
POINTS = (5, 10, 50, 200)


def shared_fraction_check():
    """Count numerical disagreements at the two common interior fractions."""
    differences = {k: 0 for k in CUTS}
    exact = 0
    for path in sorted((OUTPUT / "raw" / "50").glob("group-*.npz")):
        other = OUTPUT / "raw" / "200" / path.name
        with np.load(path) as small, np.load(other) as large:
            assert np.array_equal(small["edges"], large["edges"])
            # Weights 17/51 and 34/51 equal 67/201 and 134/201.
            ranks_50 = small["ranks"][:, [16, 33], :]
            ranks_200 = large["ranks"][:, [66, 133], :]
            exact += np.count_nonzero(ranks_50 != ranks_200)
            for k in CUTS:
                differences[k] += np.count_nonzero((ranks_50 <= k) != (ranks_200 <= k))
    return exact, differences


def analyze():
    targets, layers, pairs = read_grid_ranks("olmo", TEN / "raw" / "olmo", 10)
    targets = targets[["model", *KEYS, "five", "rank"]].rename(
        columns={"five": "5", "rank": "10"}
    )
    for points in (50, 200):
        grid, grid_layers, grid_pairs = read_grid_ranks(
            "olmo", OUTPUT / "raw" / str(points), points
        )
        assert (grid_layers, grid_pairs) == (layers, pairs) == (31, 435)
        assert targets[KEYS].equals(grid[KEYS]) and targets["5"].equals(grid.five)
        targets[str(points)] = grid["rank"]
        for field in ("lower_layer", "upper_layer", "upper_layer_numerator"):
            targets[f"{field}_{points}"] = grid[field]
    positions = {str(n): layers + pairs * n for n in POINTS}
    scores, gains, changed = summarize(
        targets, positions, [("5", "10"), ("10", "50"), ("10", "200"), ("50", "200")]
    )
    for name, table in [
        ("scores", scores),
        ("paired-gains", gains),
        ("changed-targets", changed),
        ("target-ranks", targets),
    ]:
        table.to_csv(OUTPUT / f"{name}.csv", index=False)

    lines = [
        "# OLMo J++ interpolation density",
        "Every grid covers the same 435 non-adjacent pairs of the 31 real readout layers on OLMo-3-7B-Instruct. Each pair interpolates frozen J++ vectors with weights j/(N+1) for j = 1 through N. Real layers are also eligible. The cohort has 227 held-out prompts, 286 labeled targets and five tasks.",
        "## Macro recall",
        "For each target we take its best rank across all readout positions. We average target hits within each prompt, then across prompts within each task, then equally over tasks. The target counts use the same cutoff before averaging.",
        "| Points per pair | Positions | Recall@5 | Recall@10 | Recall@20 | Targets in top 20 |\n|---:|---:|---:|---:|---:|---:|",
    ]
    macro = scores[scores.task == "macro"].set_index(["grid", "cutoff"])
    for n in POINTS:
        label = str(n)
        values = [f"{macro.at[(label, k), 'recall_pct']:.2f}%" for k in CUTS]
        count = int(macro.at[(label, 20), "hits"])
        lines[-1] += (
            "\n| "
            + " | ".join([label, f"{positions[label]:,}", *values, f"{count}/286"])
            + " |"
        )

    lines.extend(
        [
            "## Changes on paired targets",
            "Pointwise 95% intervals resample the same held-out prompts in both grids within each task (20,000 draws, seed 0).",
            "| Before | After | Recall cutoff | Macro change (pp) | 95% interval (pp) | Gained | Lost |\n|---:|---:|---:|---:|---|---:|---:|",
        ]
    )
    for row in gains.itertuples(index=False):
        lines[-1] += (
            f"\n| {row.before} | {row.after} | {row.cutoff} | {row.delta_pp:+.2f} | [{row.lo95_pp:+.2f}, {row.hi95_pp:+.2f}] | {row.gained_targets} | {row.lost_targets} |"
        )
    lines.extend(
        [
            "## Recall@20 by task",
            "| Task | 5 points | 10 points | 50 points | 200 points |\n|---|---:|---:|---:|---:|",
        ]
    )
    per_task = scores[(scores.task != "macro") & (scores.cutoff == 20)].pivot(
        index="task", columns="grid", values="recall_pct"
    )
    for task, row in per_task.iterrows():
        lines[-1] += (
            "\n| "
            + " | ".join([str(task), *[f"{row[str(n)]:.2f}%" for n in POINTS]])
            + " |"
        )

    lines.extend(
        [
            "## Targets crossing a cutoff between 50 and 200 points",
            "Both grids use evenly spaced interior points. Their only shared weights are 1/3 and 2/3, so either grid can find a better rank for an individual target.",
            "| Cutoff | Task | Prompt | Target | Rank at 50 | Rank at 200 |\n|---:|---|---|---|---:|---:|",
        ]
    )
    for _, target in changed[
        (changed.before == "50") & (changed.after == "200")
    ].iterrows():
        ranks = [str(target[n]) if target[n] <= 20 else ">20" for n in ("50", "200")]
        lines[-1] += (
            "\n| "
            + " | ".join(
                [
                    str(target.cutoff),
                    target.task,
                    target["item"],
                    target.intermediate,
                    *ranks,
                ]
            )
            + " |"
        )

    exact, cutoff_diffs = shared_fraction_check()
    lines.extend(
        [
            "## Validation",
            f"Each new run matched the historical real-layer and five-point path hit indicators at all three cutoffs. All 50 and 200 interior weights and every pair were verified against the same ordered target manifest. At the two shared weights (1/3 and 2/3) there were {exact:,} different capped ranks across {2 * pairs * len(targets):,} paired observations. At cutoffs 5, 10 and 20 there were {cutoff_diffs[5]}, {cutoff_diffs[10]} and {cutoff_diffs[20]} different hit indicators, respectively.",
            "[All task scores](scores.csv) · [Paired gains and losses](paired-gains.csv) · [Changed targets](changed-targets.csv) · [All target ranks](target-ranks.csv) · [Scorer](../../../work/nonadjacent-dense/all_pairs.py) · [Analysis](../../../work/nonadjacent-dense/analyze_olmo_density.py)",
        ]
    )
    (OUTPUT / "results.md").write_text("\n\n".join(lines) + "\n")
    print(macro.recall_pct.unstack().round(2))
    print(gains.to_string(index=False))
    print("Shared fractions:", exact, cutoff_diffs)


if __name__ == "__main__":
    analyze()
