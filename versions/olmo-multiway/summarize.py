"""Aggregate held-out OLMo target ranks using the benchmark's equal-task weights."""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.extend(
    str(HERE.parent / name) for name in ("multiway-run", "multiway-readout")
)
from sweep_profiles import NEAR_FAMILIES, PREFIX_FAMILIES

METHODS = ("seven", "all", "row4", "row5", "row4_full", "row5_full")
PAPER = [4, 8, 12, 16, 20, 24, 28]


def score(root, output):
    records, counts = [], []
    for i in range(227):
        filename = f"{i:03d}.npz"
        with (
            np.load(root / "near" / filename) as near,
            np.load(root / "prefix" / filename) as far,
        ):
            assert np.array_equal(near["targets"], far["targets"])
            assert np.array_equal(near["key"], far["key"]) and int(
                near["length"]
            ) == int(far["length"])
            task, item = near["key"].tolist()
            targets = near["targets"].tolist()
            s = int(near["length"])
            views = {n: near[n] for n in NEAR_FAMILIES["full"]}
            views.update({n: far[n] for n in PREFIX_FAMILIES})
            assert views["real"].shape == (31, len(targets)) and views[
                "other_real"
            ].shape == (93, len(targets))
            for n, v in views.items():
                if n not in ("real", "other_real"):
                    assert v.shape == (
                        16 * (s - 1) if n.startswith("prefix_") else 1024,
                        len(targets),
                    )
                assert ((v >= 1) & (v <= 21)).all()
            selected = {
                "row4": NEAR_FAMILIES["row4"],
                "row5": NEAR_FAMILIES["row5"] + PREFIX_FAMILIES,
                "row4_full": NEAR_FAMILIES["full"],
                "row5_full": NEAR_FAMILIES["full"] + PREFIX_FAMILIES,
            }
            ranks = {"seven": views["real"][PAPER].min(0), "all": views["real"].min(0)}
            lists = {"seven": len(PAPER), "all": len(views["real"])}
            best = {n: v.min(0) for n, v in views.items()}
            for method, families in selected.items():
                ranks[method] = np.minimum.reduce([best[n] for n in families])
                lists[method] = sum(len(views[n]) for n in families)
            counts.append(dict(task=task, item=item, tokens=s, **lists))
            for j, word in enumerate(targets):
                records.append(
                    dict(
                        task=task,
                        item=item,
                        intermediate=word,
                        **{m: v[j] for m, v in ranks.items()},
                    )
                )
    counts = pd.DataFrame(counts)
    ranks = (
        pd.DataFrame(records).set_index(["task", "item", "intermediate"]).sort_index()
    )
    assert len(ranks) == 286 and ranks.index.is_unique
    assert not counts.duplicated(["task", "item"]).any() and counts.task.nunique() == 5
    summaries = []
    for cutoff in (5, 10, 20):
        hits = ranks.le(cutoff)
        prompt_means = hits.groupby(level=["task", "item"]).mean()
        task_means = prompt_means.groupby(level="task").mean()
        task_means.loc["macro"] = task_means.mean()
        for task, row in task_means.iterrows():
            sample = hits if task == "macro" else hits.xs(task, level="task")
            for m in METHODS:
                summaries.append(
                    dict(
                        task=task,
                        cutoff=cutoff,
                        method=m,
                        recall_pct=100 * row[m],
                        hits=int(sample[m].sum()),
                        targets=len(sample),
                    )
                )
    summary = pd.DataFrame(summaries)
    output.mkdir(exist_ok=True, parents=True)
    ranks.to_csv(output / "target-ranks.csv")
    counts.to_csv(output / "readout-counts.csv", index=False)
    summary.to_csv(output / "scores.csv", index=False)
    ten = summary.query("cutoff == 10").pivot(
        index="task", columns="method", values="recall_pct"
    )
    print(ten.round(2))
    lines = [
        "# OLMo-3-7B-Instruct readout results",
        "",
        "Best-hit recall on 227 held-out prompts with 286 targets. The reduced nearby and full-prefix "
        "recipes were fixed on Qwen before evaluating OLMo. Each target receives credit when any "
        "readout contains an accepted token in its top ten.",
        "",
        "| Task | Seven-layer J++ | All 31 layers | Row 4 nearby | Row 5 full prefix | Row 4 unpruned | Row 5 unpruned |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for task in ("multihop", "multilingual", "typo", "association", "poetry", "macro"):
        cells = [f"{ten.loc[task, method]:.2f}%" for method in METHODS]
        lines.append("| " + " | ".join([task.capitalize(), *cells]) + " |")
    lines.extend(
        [
            "",
            "| Method | Median lists per prompt | Recall@5 | Recall@10 | Recall@20 | Top-10 targets |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    macro = summary.query("task == 'macro'").set_index(["method", "cutoff"])
    for m in METHODS:
        values = [f"{macro.loc[(m, k), 'recall_pct']:.2f}%" for k in (5, 10, 20)]
        lines.append(
            "| "
            + " | ".join(
                [
                    m,
                    f"{counts[m].median():,.0f}",
                    *values,
                    f"{macro.loc[(m, 10), 'hits']}/286",
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "[Target ranks](target-ranks.csv) · [All scores](scores.csv) · "
            "[Readouts per prompt](readout-counts.csv)",
            "",
        ]
    )
    (output / "results.md").write_text("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    score(args.root, args.output)
