"""Audit a public, fixed collection of lists and the hybrid's marginal contribution."""

import json

import numpy as np
import pandas as pd
from learn import OUT
from report import paired, scores

KEYS = ["cohort", "task", "item", "uid", "target"]


def main():
    old = pd.read_csv(OUT / "sweep-ranks.csv").set_index(KEYS)
    preds = pd.read_csv(OUT / "hybrid-ranks.csv").set_index(KEYS).reindex(old.index)
    winner = json.loads((OUT / "hybrid-selection.json").read_text())["winner"]
    out = old[["real", "all_views", "archived_pairs", "archived_plus_new"]].copy()
    out["hybrid_single"] = preds[winner]
    out["real_plus_hybrid"] = np.minimum(out.real, out.hybrid_single)
    out["all_views_plus_hybrid"] = np.minimum(out.all_views, out.hybrid_single)
    out["archived_pairs_plus_hybrid"] = np.minimum(
        out.archived_pairs, out.hybrid_single
    )
    out["archived_plus_new_plus_hybrid"] = np.minimum(
        out.archived_plus_new, out.hybrid_single
    )
    prefixpath = OUT / "prefix-sweep-ranks.csv"
    if prefixpath.exists():
        prefix = pd.read_csv(prefixpath).set_index(KEYS).reindex(out.index)
        out["new_views_plus_prefix"] = prefix.new_views_plus_prefix
        choice = json.loads((OUT / "prefix-selection.json").read_text())["winner"]
        updated = pd.read_csv(OUT / "prefix-reader-ranks.csv").set_index(KEYS)
        assert updated.index.is_unique and set(updated.index) == set(out.index)
        out["prefix_selected_single"] = updated[choice].reindex(out.index)
        out["new_views_plus_prefix_and_selected"] = np.minimum(
            out.new_views_plus_prefix, out.prefix_selected_single
        )
        out["new_views_plus_prefix_and_hybrid"] = np.minimum(
            prefix.new_views_plus_prefix, out.hybrid_single
        )
        out["plus_prefix"] = prefix.prior_plus_all_prefix
        out["plus_prefix_and_hybrid"] = np.minimum(
            prefix.prior_plus_all_prefix, out.hybrid_single
        )
    out = out.reset_index()
    out.to_csv(OUT / "union-ranks.csv", index=False)
    agg = scores(out)
    agg.to_csv(OUT / "union-scores.csv", index=False)
    comp = [
        ("real", "real_plus_hybrid"),
        ("all_views", "all_views_plus_hybrid"),
        ("real", "all_views_plus_hybrid"),
    ]
    if prefixpath.exists():
        comp.extend(
            [
                ("all_views", "new_views_plus_prefix"),
                ("all_views_plus_hybrid", "new_views_plus_prefix_and_hybrid"),
            ]
        )
    paired(out, comp).to_csv(OUT / "union-paired.csv", index=False)
    rescue = out[(out.all_views > 10) & (out.hybrid_single <= 10)]
    rescue[KEYS + ["all_views", "hybrid_single"]].to_csv(
        OUT / "hybrid-top10-rescues.csv", index=False
    )
    rows = []
    for cohort, sub in out.groupby("cohort"):
        rng = np.random.default_rng(0)
        v = (
            sub.assign(hit=sub.all_views_plus_hybrid <= 10)
            .groupby(["task", "uid"])
            .hit.mean()
        )
        draws = []
        for t in sorted(sub.task.unique()):
            a = v.loc[t].to_numpy()
            n = len(a)
            draws.append(rng.multinomial(n, np.full(n, 1 / n), size=20000) @ a / n)
        l, h = np.quantile(100 * np.mean(draws, axis=0), [0.025, 0.975])
        rows.append(
            {
                "cohort": cohort,
                "method": "all_views_plus_hybrid",
                "cutoff": 10,
                "lo": l,
                "hi": h,
            }
        )
    pd.DataFrame(rows).to_csv(OUT / "union-intervals.csv", index=False)
    print(
        agg.query("task=='macro' and cutoff==10")
        .pivot(index="method", columns="cohort", values="recall_pct")
        .round(2)
    )
    print(rows)


if __name__ == "__main__":
    main()
