"""Aggregate paired swap ranks and requested/realized edit norms on the frozen cohort."""

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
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
    assert len(d["rows"]) == 168
    clean = d["paired_clean"]
    for row in d["rows"]:
        trials.append(
            dict(
                index=d["index"],
                item=d["name"],
                source=d["source"],
                target=d["target"],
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
for (method, s), a in groups.items():
    assert len(a) == len(files)
    ref = "vanilla"
    if method.startswith("matched_"):
        ref = "matched_hit_" + method.split("_")[-1]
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
    summary.append(x)
save("trials", trials)
save("summary", summary)
print(
    len(files),
    "prompts",
    len(trials),
    "rows",
    sum(r["clean_original"] != 1 for r in trials) // 119,
    "clean top-1 changes",
)
