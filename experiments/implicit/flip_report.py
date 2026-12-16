"""Interchange of who acts on whom. Require the joint reversal of two answers."""

from analysis import OUT, read, save_csv, pct, boot
from collections import defaultdict
from statistics import mean


def inspect(folder, model):
    files = sorted(folder.glob("[0-9]*.json"))
    if len(files) != 66:
        return [], []
    data = [read(f) for f in files]
    items = []
    assert len({r["case"]["group"] for r in data}) == 66
    assert [r["i"] for r in data] == list(range(66))
    for r in data:
        if "skip" in r:
            continue
        a, b = r["answers"]
        assert a["control"] == b["control"] and a["heads"] == b["heads"]
        assert set(r["terms"]).isdisjoint(a["control"])
        assert all(r["start"] <= i < r["stop"] for i in r["terms"] + a["control"])
        methods = list(a["outputs"])
        # Require all four original answers for the strongest cohort. A separate
        # two-name analysis requires the unedited rank to strictly beat its rival.
        trials = {}
        for k in methods:
            for d in [0, 1]:
                z = {}
                for q, res in enumerate((a, b)):
                    y = d ^ q
                    old, new = y, 1 - y
                    row = res["outputs"][k]
                    ranks = row["ranks"][d]
                    mass = row["logmass"][d]
                    baseline = res["outputs"]["base"]["logmass"][d]
                    z[q] = dict(
                        right=ranks[old] == 1 and ranks[new] > 1,
                        flip=ranks[new] == 1 and ranks[old] > 1,
                        correct=ranks[old] < ranks[new],
                        switched=ranks[new] < ranks[old],
                        delta=(mass[new] - mass[old]) - (baseline[new] - baseline[old]),
                    )
                trials[k, d] = dict(
                    clean=all(x["right"] for x in z.values()),
                    clear=all(x["correct"] for x in z.values()),
                    agent=z[0]["flip"],
                    patient=z[1]["flip"],
                    both=all(x["flip"] for x in z.values()),
                    both_relative=all(x["switched"] for x in z.values()),
                    shift=(z[0]["delta"] + z[1]["delta"]) / 2,
                )
        qualifies = all(trials["base", d]["clean"] for d in [0, 1])
        clear = all(trials["base", d]["clear"] for d in [0, 1])
        for (k, d), z in trials.items():
            items.append(
                dict(
                    model=model,
                    case=r["case"]["key"],
                    verb=r["case"]["verb"],
                    group=r["case"]["group"],
                    direction=d,
                    arm=k,
                    eligible=int(qualifies),
                    preferred=int(clear),
                    agent=int(z["agent"]),
                    patient=int(z["patient"]),
                    joint=int(z["both"]),
                    joint_relative=int(z["both_relative"]),
                    delta=z["shift"],
                )
            )
    tab = []
    for subset in ("all", "eligible", "preferred"):
        groups = defaultdict(list)
        for row in items:
            if subset == "all" or row[subset]:
                groups[row["arm"]].append(row)
        for key, vs in groups.items():
            pair = defaultdict(list)
            for t in vs:
                pair[t["case"]].append(t)
            assert all(len(v) == 2 for v in pair.values())
            count = lambda k: sum(r[k] for r in vs)
            both = lambda k: sum(all(t[k] for t in row) for row in pair.values())
            lo, hi = boot([r["joint"] for r in vs], [r["case"] for r in vs])
            tab.append(
                dict(
                    model=model,
                    subset=subset,
                    arm=key,
                    scanned=len(data),
                    scoreable=len(data) - sum("skip" in x for x in data),
                    pairs=len(pair),
                    n=len(vs),
                    agent=count("agent"),
                    patient=count("patient"),
                    joint=count("joint"),
                    joint_pct=pct([x["joint"] for x in vs]),
                    joint_low=lo,
                    joint_high=hi,
                    both_directions=both("joint"),
                    joint_relative=count("joint_relative"),
                    both_relative=both("joint_relative"),
                    avg_shift=round(mean(x["delta"] for x in vs), 4),
                )
            )
    return tab, items


if __name__ == "__main__":
    table = []
    rows = []
    for m in ("olmo", "qwen", "gemma"):
        a, b = inspect(OUT / "implicit-v1-volta" / m / "flip", m)
        table.extend(a)
        rows.extend(b)
    save_csv("event_edits", table)
    save_csv("event_trials", rows)
    print("Edits", len(rows))
