"""Paired result tables; one item file is committed after its candidate archive."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "results/three-lens-evals"
SIZES = {"suppression": 440, "arithmetic": 55, "swap": 90, "swap-sweep": 90}


def methods(st):
    prefix = [st[k]["rank"] for k in st if k.isdigit()]
    return {
        "current": st["current"]["rank"],
        "prefix_single": st["1"]["rank"],
        "search": min(prefix),
    }


def save(df, path):
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def recall(df, keys):
    return (
        df.assign(recall1=df["rank"].le(1), recall10=df["rank"].le(10))
        .groupby(keys, dropna=False)
        .agg(
            queries=("rank", "size"),
            recall1=("recall1", "mean"),
            recall10=("recall10", "mean"),
            median_rank=("rank", "median"),
        )
        .reset_index()
    )


def suppression(items, d):
    rows = []
    for x in items:
        for r in x["rows"]:
            for method, rank in methods(r["stages"]).items():
                rows.append(
                    dict(
                        item=x["index"],
                        category=x["category"],
                        visible=x["visible_match"],
                        arm=r["arm"],
                        band=r["band"],
                        end=r["end"],
                        condition=r["condition"],
                        method=method,
                        rank=rank,
                    )
                )
    data = pd.DataFrame(rows)
    keys = ["item", "arm", "band", "condition", "method"]
    item = (
        data.assign(hit=data["rank"].le(10), recip=1 / data["rank"])
        .groupby(keys)[["hit", "recip"]]
        .mean()
        .reset_index()
    )
    save(
        item.groupby(keys[1:])[["hit", "recip"]].mean().reset_index(),
        d / "trajectories.csv",
    )
    paired = data.pivot(
        index=["item", "arm", "band", "end", "method"],
        columns="condition",
        values="rank",
    ).reset_index()
    assert not paired[["focus", "suppress", "neutral", "none"]].isna().any().any()
    paired["win"] = paired.focus < paired.suppress
    paired["tie"] = paired.focus == paired.suppress
    paired["rr_difference"] = 1 / paired.focus - 1 / paired.suppress
    cols = ["win", "tie", "rr_difference"]
    by = paired.groupby(["item", "arm", "band", "method"])[cols].mean().reset_index()
    save(by, d / "paired-by-item.csv")
    save(
        by.groupby(["arm", "band", "method"])[cols].mean().reset_index(),
        d / "focus-vs-suppress.csv",
    )
    save(data, d / "endpoint-ranks.csv")


def arithmetic(items, d):
    rows = []
    comparisons = []
    for x in items:
        for r in x["rows"]:
            both = r["stages"]
            for condition, st in both.items():
                for method, rank in methods(st).items():
                    rows.append(
                        dict(
                            item=x["index"],
                            arm=r["arm"],
                            role=r["role"],
                            word=r["foil"] if condition == "foil" else r["word"],
                            condition=condition,
                            greedy_correct=x["correct"],
                            visible=r["visible"][int(condition == "foil")],
                            method=method,
                            rank=rank,
                        )
                    )
            if set(both) == {"true", "foil"}:
                for method, pos in methods(both["true"]).items():
                    neg = methods(both["foil"])[method]
                    comparisons.append(
                        dict(
                            item=x["index"],
                            arm=r["arm"],
                            role=r["role"],
                            method=method,
                            win=pos < neg,
                            tie=pos == neg,
                            loss=pos > neg,
                        )
                    )
    frame = pd.DataFrame(rows)
    save(frame, d / "all-ranks.csv")
    keys = ["arm", "method", "role", "condition"]
    for part, subset in [
        ("all", frame),
        ("greedy-correct", frame[frame.greedy_correct]),
        ("absent", frame[~frame.visible]),
    ]:
        save(recall(subset, keys), d / f"recall-{part}.csv")
    pair = pd.DataFrame(comparisons)
    save(
        pair.groupby(["arm", "role", "method"])
        .agg(
            pairs=("win", "size"),
            win=("win", "mean"),
            tie=("tie", "mean"),
            loss=("loss", "mean"),
        )
        .reset_index(),
        d / "true-vs-foil.csv",
    )


def swap(items, d):
    sweeping = d.name == "swap-sweep"
    keys = ["arm", "condition", "strength"] if sweeping else ["arm", "condition"]
    rows = []
    for x in items:
        for p in x["patches"]:
            if sweeping and p.get("strength", 1.0) not in (0.5, 1.0, 2.0, 4.0):
                continue
            rows.append(
                dict(
                    item=x["index"],
                    arm=p["arm"],
                    condition=p["condition"],
                    strength=p.get("strength", 1.0),
                    rank=p["target_rank"],
                    clean_source=x["clean"]["source_rank"],
                    clean_target=x["clean"]["target_rank"],
                    delta_log_odds=p["delta_log_odds"],
                    applied_l2=p["applied_l2"],
                    sites=len(p["sites"]),
                    skip=len(p["skipped_sites"]),
                )
            )
    frame = pd.DataFrame(rows)
    save(frame, d / "per-intervention.csv")
    results = []
    for k in (1, 5):
        eligible = frame[
            frame.clean_source.eq(1) & ((k == 1) | frame.clean_target.gt(5))
        ]
        s = (
            eligible.assign(hit=eligible["rank"].le(k))
            .groupby(keys)
            .agg(
                eligible=("hit", "size"),
                hits=("hit", "sum"),
                success=("hit", "mean"),
                mean_delta_log_odds=("delta_log_odds", "mean"),
                median_l2=("applied_l2", "median"),
            )
            .reset_index()
        )
        results.append(s.assign(cutoff=k))
    table = pd.concat(results, ignore_index=True)
    save(table, d / "swap-success.csv")
    if sweeping:
        winners = []
        for grid, maximum in [("published", 4)]:
            top1 = table[table.cutoff.eq(1) & table.strength.le(maximum)]
            best = top1.sort_values(["success", "strength"], ascending=[False, True])
            chosen = best.drop_duplicates(["arm", "condition"])[keys]
            winners.append(table.merge(chosen, on=keys).assign(grid=grid))
        save(pd.concat(winners, ignore_index=True), d / "best-strength.csv")


def main(model, task):
    d = ROOT / model / task
    items = [json.loads((d / f"{i:03d}.json").read_text()) for i in range(SIZES[task])]
    assert [x["index"] for x in items] == list(range(SIZES[task]))
    {
        "suppression": suppression,
        "arithmetic": arithmetic,
        "swap": swap,
        "swap-sweep": swap,
    }[task](items, d)
    print("Validated", len(items), model, task, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("task", choices=SIZES)
    a = p.parse_args()
    main(a.model, a.task)
