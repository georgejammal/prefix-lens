"""Aggregate paired swap ranks and requested/realized edit norms on the frozen cohort."""

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from math import comb

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1] / "outputs"
OUT = ROOT / HERE.name
files = sorted((OUT / "qwen").glob("???.json"))
trials = []
assert files and len(files) <= 67
digest = hashlib.sha256(
    (HERE / "plans.py").read_bytes() + (HERE / "evaluate.py").read_bytes()
).hexdigest()
for path in files:
    d = json.loads(path.read_bytes())
    ref = (ROOT / "kv-edge-swap-v1/qwen" / path.name).read_bytes()
    assert d["digest"] == digest and hashlib.sha256(ref).hexdigest() == d["frozen"]
    old = json.loads(ref)
    assert old["clean"]["original_rank"] == 1
    plan = d["plan"]
    assert plan["hits"] == [
        i for i, v in enumerate(old["selected"]["pair_ranks"]) if v <= 10
    ]
    assert len(d["rows"]) == 105
    clean = d["paired_clean"]
    assert len({(r["method"], r["strength"]) for r in d["rows"]}) == 105
    coords = old["selected"]["pair_coords"]
    ranks = old["selected"]["pair_ranks"]
    t = len(old["tokens"]) - 1
    ordered = {}
    for k in sorted(plan["hits"], key=ranks.__getitem__):
        i, j, lag = coords[k]
        ordered.setdefault((j, t - lag), k)
    assert list(ordered) == list(map(tuple, plan["edges"]))
    assert len(set(map(tuple, plan["random_edges"]))) == len(ordered)
    for row in d["rows"]:
        assert row["attention_l2"] == [0, 0]
        m = row["method"]
        if m == "vanilla":
            budget = 7 * t
            sites = {(l, p) for l in range(8, 63, 8) for p in range(1, t + 1)}
        else:
            budget = len(ordered) if m.endswith("_all") else int(m.rsplit("_", 1)[1])
            bank = plan["random_edges" if m.startswith("random_") else "edges"]
            sites = {(j - int("producer" in m), p) for j, p in bank[:budget]}
            assert len(sites) == min(budget, len(ordered))
        trials.append(
            dict(
                index=d["index"],
                item=d["name"],
                source=d["source"],
                target=d["target"],
                budget=budget,
                sites=len(sites),
                layers=len(set(l for l, p in sites)),
                tokens=len(set(p for l, p in sites)),
                n_hits=len(plan["hits"]),
                n_current=len(plan["current"]),
                n_edges=len(plan["edges"]),
                method=row["method"],
                strength=row["strength"],
                top5_eligible=old["clean"]["swap_rank"] > 5,
                original_rank=row["original_rank"],
                swap_rank=row["swap_rank"],
                clean_original=clean["original_rank"],
                clean_swap=clean["swap_rank"],
                hit1=int(row["swap_rank"] == 1),
                hit5=int(row["swap_rank"] <= 5),
                gap_change=row["gap"] - clean["gap"],
                word=row["first_word"],
                residual_requested=row["residual_l2"][0],
                residual_realized=row["residual_l2"][1],
                attention_requested=row["attention_l2"][0],
                attention_realized=row["attention_l2"][1],
            )
        )


def save(name, rows):
    with (OUT / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


groups = defaultdict(dict)
for r in trials:
    groups[r["method"], r["strength"]][r["item"]] = r
summary = []
random_checks = []
for (method, s), a in groups.items():
    assert len(a) == len(files)
    ref = "vanilla"

    baseline = groups[ref, s]
    x = dict(method=method, strength=s, reference=ref)
    for k in (1, 5):
        cohort = {i for i in a if k == 1 or a[i]["top5_eligible"]}
        if len(files) == 67:
            assert len(cohort) == (67 if k == 1 else 58)
        h, b = [
            {i for i in cohort if bank[i]["swap_rank"] <= k} for bank in (a, baseline)
        ]
        n = len(h ^ b)
        p = min(
            1,
            2 * sum(comb(n, j) for j in range(min(len(h - b), len(b - h)) + 1)) / 2**n,
        )
        x.update(
            {
                f"top{k}_{key}": v
                for key, v in dict(
                    hits=len(h),
                    n=len(cohort),
                    percent=round(100 * len(h) / len(cohort), 2) if cohort else "",
                    gained=len(h - b),
                    lost=len(b - h),
                    paired_p_unadjusted=p,
                ).items()
            }
        )
    for key in [
        "gap_change",
        "residual_requested",
        "residual_realized",
        "attention_requested",
        "attention_realized",
    ]:
        x["mean_" + key] = mean(t[key] for t in a.values())
    x["median_sites"] = median(t["sites"] for t in a.values())
    x["mean_sites"] = mean(t["sites"] for t in a.values())
    x["full_budget"] = sum(t["sites"] == t["budget"] for t in a.values())
    summary.append(x)
    if method.startswith(("output_", "producer_")):
        b = groups["random_" + method, s]
        assert all(a[i]["sites"] == b[i]["sites"] for i in a)
        for k in (1, 5):
            items = {i for i in a if k == 1 or a[i]["top5_eligible"]}
            h, v = [{i for i in items if bank[i]["swap_rank"] <= k} for bank in (a, b)]
            n = len(h ^ v)
            p = min(
                1,
                2
                * sum(comb(n, j) for j in range(min(len(h - v), len(v - h)) + 1))
                / 2**n,
            )
            random_checks.append(
                dict(
                    method=method,
                    strength=s,
                    cutoff=k,
                    n=len(items),
                    hits=len(h),
                    random_hits=len(v),
                    gained=len(h - v),
                    lost=len(v - h),
                    paired_p_unadjusted=p,
                    mean_realized_l2=mean(t["residual_realized"] for t in a.values()),
                    random_mean_realized_l2=mean(
                        t["residual_realized"] for t in b.values()
                    ),
                )
            )
save("random-controls", random_checks)
save("trials", trials)
save("summary", summary)
print(
    len(files),
    "prompts",
    len(trials),
    "rows",
    sum(r["clean_original"] != 1 for r in trials) // 105,
    "clean top-1 changes",
)
