"""Compare the same number of distinct predictions and all off-diagonal prompt pairings.
This also gives a second scoring implementation for the end-point metrics.
"""

import csv, sys
import numpy as np
from audit import OUT, BENCH, PHASES, load
from metrics import write


def ordered(x):
    y = x.ravel()
    _, first = np.unique(y, return_index=True)
    out = y[np.sort(first)]
    return out[out >= 0]


def macro(vals, task):
    return 100 * np.mean(
        [np.mean(vals[task == t], axis=0) for t in sorted(set(task))], axis=0
    )


def direct(cases, groups):
    """One independent binary hit per concept. Collapse predictions to unique IDs."""
    np.array([c["task"] for c in cases])
    per = []
    wrong = []
    for i, c in enumerate(cases):
        ids = groups[i]
        matched = set(map(int, ids))
        y = list(c["labels"].values())
        per.append(np.mean([not matched.isdisjoint(v) for v in y]))
        off = [
            np.mean([not matched.isdisjoint(v) for v in c2["labels"].values()])
            for k, c2 in enumerate(cases)
            if c2["task"] == c["task"] and k != i
        ]
        wrong.append(np.mean(off))
    return np.array(per), np.array(wrong)


def eligible(k):
    if ".final." in k:
        return True
    if any(
        p in k
        for p in [
            ".lexical.",
            ".surface.",
            ".hybrid.",
            ".adaptive.",
            ".contrast.",
            ".centroid.",
            ".learnedcue.",
            ".tangent.",
            ".ranker.",
            ".pursuit.",
            ".simple.",
            ".blend.",
            ".innovation.",
            ".fusion.",
            ".mass.",
        ]
    ):
        return True
    return k.split(".")[1] in {
        "current",
        "seven",
        "recent",
        "single",
        "native",
        "reverse",
        "route_value",
        "graph",
        "tree",
        "native_write",
        "residual",
    }


def main(m):
    cases = load(BENCH / (m + ".json"))
    score = {
        row["method"]: float(row["recall10"])
        for row in csv.DictReader(open(OUT / m / "scores.csv"))
        if row["subset"] == "all"
        and row["task"] == "macro"
        and row["list_cap"] == "100"
    }
    groupsfile = OUT / m / "surface/groups.npz"
    with np.load(groupsfile) as f:
        groups = f["groups"]
    tasks = np.array([c["task"] for c in cases])
    rows = []
    null = []
    words = []
    for phase in PHASES:
        path = OUT / m / (phase + "-predictions.npz")
        if not path.exists():
            continue
        with np.load(path) as a:
            names = a["names"].tolist()
            pred = a["pred"]
        for j, k in enumerate(names):
            if not eligible(k):
                continue
            ids = [ordered(p) for p in pred[:, j]]
            per, off = direct(cases, ids)
            right = macro(per, tasks)
            wrong = macro(off, tasks)
            assert abs(right - score[k]) < 1e-4, (m, k, right, score[k])
            null.append(
                dict(
                    model=m,
                    method=k,
                    recall10=round(right, 5),
                    other_prompt=round(wrong, 5),
                    delta_pp=round(right - wrong, 5),
                )
            )
            sizes = np.array([len(x) for x in ids])
            wordcounts = [len(np.unique(groups[x])) for x in ids]
            words.append(
                dict(
                    model=m,
                    method=k,
                    mean_distinct_ids=round(sizes.mean(), 3),
                    mean_distinct_forms=round(float(np.mean(wordcounts)), 3),
                )
            )
            mincount = int(sizes.min())
            for cap in (25, 50, 100, 200, 300, 500, 750, 900):
                if cap > mincount:
                    continue
                hits = []
                for i, c in enumerate(cases):
                    present = set(ids[i][:cap])
                    hits.append(
                        np.mean(
                            [not present.isdisjoint(v) for v in c["labels"].values()]
                        )
                    )
                rows.append(
                    dict(
                        model=m,
                        method=k,
                        distinct_ids=cap,
                        recall=round(macro(np.array(hits), tasks), 5),
                    )
                )
        print(m, "independent checks", phase, len(null), flush=True)
    write(OUT / m / "matched-coverage.csv", rows)
    write(OUT / m / "off-diagonal.csv", null)
    write(OUT / m / "word-breadth.csv", words)


if __name__ == "__main__":
    for m in sys.argv[1:] or ["olmo", "qwen"]:
        main(m)
