"""Score 63 real J++ readouts plus one learned list per prompt."""

import json

import pandas as pd
from learn import OUT
from report import paired, scores

KEYS = ["cohort", "task", "item", "uid", "target"]


def main():
    sweep = pd.read_csv(OUT / "sweep-ranks.csv", keep_default_na=False).set_index(KEYS)
    base = sweep[["real"]].copy()
    methods = [
        ("direct", "cross_routed_4", "routed_four"),
        ("direct", "cross_fixed_8", "fixed_eight"),
        (
            "reader",
            json.loads((OUT / "selection.json").read_text())["winner"],
            "evidence",
        ),
        (
            "hybrid",
            json.loads((OUT / "hybrid-selection.json").read_text())["winner"],
            "hybrid",
        ),
    ]
    if (OUT / "prefix-reader-ranks.csv").exists():
        methods.extend(
            [("prefix-reader", x, x) for x in ("prefix_hidden", "prefix_hybrid")]
        )
    for source, column, name in methods:
        ranks = pd.read_csv(
            OUT / (source + "-ranks.csv"), keep_default_na=False
        ).set_index(KEYS)
        assert set(base.index) == set(ranks.index)
        aligned = ranks[column].reindex(base.index)
        base[name] = base.real.where(base.real <= aligned, aligned)
    base = base.reset_index()
    agg = scores(base)
    agg.to_csv(OUT / "real-plus-one-scores.csv", index=False)
    paired(base, [("real", name) for _, _, name in methods]).to_csv(
        OUT / "real-plus-one-paired.csv", index=False
    )
    print(
        agg.query("task=='macro' and cutoff==10")
        .pivot(index="method", columns="cohort", values="recall_pct")
        .round(2)
    )


if __name__ == "__main__":
    main()
