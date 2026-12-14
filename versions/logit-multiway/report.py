"""Audit exact search budgets and compare Logit Lens/J++ on identical targets."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "work/multiway-readout"))
from sweep_profiles import NEAR_FAMILIES, PREFIX_FAMILIES

OUT = ROOT / "outputs/Logit-multiway-readout"
INDEX = ["task", "item", "intermediate"]
METHODS = ["seven", "all", "row4", "row5"]
TASKS = ["multihop", "multilingual", "typo", "association", "poetry", "macro"]


def read_model(model):
    layers, stride, prompts, targets = (
        (63, 8, 329, 526) if model == "qwen" else (31, 4, 227, 286)
    )
    raw = OUT / model
    records, budgets = [], []
    for i in range(prompts):
        with np.load(raw / f"{i:03d}.npz") as data:
            task, item = data["key"].tolist()
            words = data["targets"].tolist()
            length = int(data["length"])
            uid = data["uid"].item()
            assert data["cosine"].item() > 0.95
            counts, best = {}, {}
            for family in NEAR_FAMILIES["row4"] + PREFIX_FAMILIES:
                block = data[family]
                n = {"real": layers, "other_real": 3 * layers}.get(
                    family, 16 * (length - 1) if family.startswith("prefix_") else 1024
                )
                assert (
                    block.shape == (n, len(words))
                    and ((1 <= block) & (block <= 21)).all()
                )
                counts[family] = n
                best[family] = block.min(0)
            ranks = {
                "seven": data["real"][np.arange(1, 8) * stride].min(0),
                "all": best["real"],
            }
            budget = {"seven": 7, "all": layers}
            for row, groups in [
                ("row4", NEAR_FAMILIES["row4"]),
                ("row5", NEAR_FAMILIES["row5"] + PREFIX_FAMILIES),
            ]:
                ranks[row] = np.minimum.reduce([best[group] for group in groups])
                budget[row] = sum(counts[group] for group in groups)
            budgets.append(dict(uid=uid, task=task, item=item, **budget))
            for j, word in enumerate(words):
                records.append(
                    dict(
                        task=task,
                        item=item,
                        intermediate=word,
                        **{k: v[j] for k, v in ranks.items()},
                    )
                )
    ranks = pd.DataFrame(records).set_index(INDEX).sort_index()
    counts = pd.DataFrame(budgets)
    assert len(ranks) == targets and ranks.index.is_unique
    assert not counts.duplicated(["task", "item"]).any() and counts.uid.is_unique
    if model == "olmo":
        root = ROOT / "outputs/OLMo-multiway-readout"
        jpp = (
            pd.read_csv(root / "target-ranks.csv", keep_default_na=False)
            .set_index(INDEX)[["row4", "row5"]]
            .sort_index()
        )
        previous = pd.read_csv(
            root / "readout-counts.csv", keep_default_na=False
        ).set_index(["task", "item"])
        pd.testing.assert_frame_equal(
            counts.set_index(["task", "item"])[METHODS].sort_index(),
            previous[METHODS].sort_index(),
        )
    else:
        root = ROOT / "outputs/Qwen-multiway-readout"

        def read(row):
            tab = pd.read_csv(root / f"{row}-sweep-ranks.csv", keep_default_na=False)
            return (
                tab.query("cohort=='released'")
                .rename(columns={"target": "intermediate"})
                .set_index(INDEX)[row]
            )

        jpp = pd.concat([read("row4"), read("row5")], axis=1).sort_index()
        for row in counts.itertuples():
            with np.load(root / "prefix-evidence" / f"{row.uid}.npz") as orig:
                assert row.row4 == 7420 and row.row5 == 3324 + int(orig["counts"].sum())
    assert ranks.index.equals(jpp.index)
    original = (
        pd.read_csv(
            ROOT
            / f"outputs/Recall-at-20/nonadjacent/{model}/Logit/original/targets.csv",
            keep_default_na=False,
        )
        .set_index(INDEX)
        .sort_index()
    )
    assert original.index.equals(ranks.index)
    changed = sum(ranks["all"].le(10) != original["best_rank_capped_21_N0"].le(10))
    print(
        model,
        "all-layer top-10 differences vs independent archived control",
        changed,
        "/",
        targets,
    )
    ranks.to_csv(raw / "target-ranks.csv")
    counts.to_csv(raw / "readout-counts.csv", index=False)
    return ranks.join(jpp.add_prefix("jpp_")), counts


def main():
    summaries, comparisons = [], []
    rng = np.random.default_rng(0)
    for model in ("qwen", "olmo"):
        ranks, counts = read_model(model)
        for cutoff in (5, 10, 20):
            hits = ranks.le(cutoff)
            prompts = hits.groupby(level=["task", "item"]).mean()
            per_task = prompts.groupby(level="task").mean()
            per_task.loc["macro"] = per_task.mean()
            for task, row in per_task.iterrows():
                subset = hits if task == "macro" else hits.xs(task)
                lists = counts if task == "macro" else counts.loc[counts.task == task]
                for method in row.index:
                    summaries.append(
                        dict(
                            model=model,
                            task=task,
                            method=method,
                            cutoff=cutoff,
                            recall_pct=100 * row[method],
                            hits=int(subset[method].sum()),
                            targets=len(subset),
                            median_lists=lists[method.removeprefix("jpp_")].median(),
                        )
                    )
            if cutoff == 10:
                for before, after in [
                    ("seven", "row4"),
                    ("seven", "row5"),
                    ("row4", "row5"),
                    ("row4", "jpp_row4"),
                    ("row5", "jpp_row5"),
                ]:
                    delta = prompts[after] - prompts[before]
                    samples = [
                        rng.choice(g.to_numpy(), size=(20000, len(g))).mean(1)
                        for _, g in delta.groupby(level="task")
                    ]
                    lo, hi = 100 * np.quantile(np.mean(samples, axis=0), [0.025, 0.975])
                    comparisons.append(
                        dict(
                            model=model,
                            before=before,
                            after=after,
                            difference_pp=100
                            * delta.groupby(level="task").mean().mean(),
                            ci_low=lo,
                            ci_high=hi,
                            gained=int((hits[after] & ~hits[before]).sum()),
                            lost=int((hits[before] & ~hits[after]).sum()),
                        )
                    )
    summary = pd.DataFrame(summaries)
    summary.to_csv(OUT / "scores.csv", index=False)
    pd.DataFrame(comparisons).to_csv(OUT / "paired-differences.csv", index=False)
    ten = summary.query("cutoff==10").pivot(
        index="task", columns=["model", "method"], values="recall_pct"
    )
    print(ten.loc[TASKS].round(2).to_string())
    lines = [
        "# Logit Lens with nearby-token and full-prefix search",
        "",
        "Both models use the reduced row 4 and row 5 recipes from the J++ comparison. "
        "Each recipe mixes raw residuals and uses the frozen model-specific final normalization, "
        "vocabulary head, semantic filter and token-ID tie rule. The centering vectors are "
        "averages of raw activations from the original fitting prompts (80 for Qwen, 54 for OLMo). "
        "The held-out cohort contains 329 prompts and 526 targets for Qwen, and 227 prompts "
        "and 286 targets for OLMo. A hit at cutoff ten means that at least one eligible list "
        "puts an accepted variant in its top ten. Macro recall weights tasks equally.",
        "",
    ]
    for model, label in [("qwen", "Qwen3.6-27B"), ("olmo", "OLMo-3-7B-Instruct")]:
        lines += [
            f"## {label}",
            "",
            "| Task | Logit seven | Logit all | Logit row 4 | J++ row 4 | Logit row 5 | J++ row 5 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for t in TASKS:
            numbers = [
                f"{ten.loc[t, (model, m)]:.2f}%"
                for m in ("seven", "all", "row4", "jpp_row4", "row5", "jpp_row5")
            ]
            lines.append("| " + " | ".join([t.capitalize(), *numbers]) + " |")
        lines.append("")
    lines.append(
        "[Scores at cutoffs 5, 10 and 20](scores.csv) · [Paired prompt-bootstrap differences at cutoff 10](paired-differences.csv)"
    )
    (OUT / "results.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
