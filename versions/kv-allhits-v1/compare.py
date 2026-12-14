"""Matched-strength comparisons on exactly the same prompt IDs."""

from pathlib import Path
import csv
from collections import defaultdict
from math import comb
from statistics import mean

ROOT = Path(__file__).resolve().parents[2] / "outputs"
out = ROOT / "kv-allhits-v1"
ranks = defaultdict(dict)
for tag in ("allhits", "producer"):
    fn = ROOT / ("kv-" + tag + "-v1") / "trials.csv"
    if not fn.exists():
        continue
    for row in csv.DictReader(fn.open()):
        method = row["method"]
        if tag == "producer" and method == "vanilla":
            continue
        ranks[method, float(row["strength"])][row["item"]] = row
pairs = [
    ("both_local", "current_local"),
    ("both_all", "current_all"),
    ("both_all", "both_local"),
    ("residual_all", "residual_local"),
    ("producer_local", "output_local"),
    ("producer_all", "output_all"),
    ("producer_joint_local", "producer_current_local"),
    ("producer_joint_all", "producer_current_all"),
    ("producer_joint_local", "both_local"),
    ("producer_joint_all", "both_all"),
    ("producer_current_local", "residual_local"),
    ("producer_current_all", "residual_all"),
    ("producer_current_local", "current_local"),
    ("producer_current_all", "current_all"),
    ("producer_joint_zero", "producer_joint_all"),
    ("producer_current_zero", "producer_current_all"),
    ("both_zero", "both_all"),
    ("vanilla_zero", "vanilla"),
]
for scope in ("all", "local"):
    for k in ("miss", "random", "orthogonal"):
        pairs.append(("matched_hit_" + scope, "matched_" + k + "_" + scope))
for method in sorted({m for m, s in ranks}):
    if not method.startswith("matched_") and method != "vanilla":
        pairs.append((method, "vanilla"))
rows = []
for a, b in pairs:
    for s in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0):
        x, y = ranks[a, s], ranks[b, s]
        items = set(x) & set(y)
        if not items:
            continue
        for k in (1, 5):
            cohort = {i for i in items if k == 1 or x[i]["top5_eligible"] == "True"}
            if not cohort:
                continue
            h, v = [
                {i for i in cohort if int(bank[i]["swap_rank"]) <= k} for bank in (x, y)
            ]
            n = len(h ^ v)
            p = min(
                1,
                2
                * sum(comb(n, j) for j in range(min(len(h - v), len(v - h)) + 1))
                / 2**n,
            )
            rows.append(
                dict(
                    method=a,
                    reference=b,
                    strength=s,
                    k=k,
                    n=len(cohort),
                    hits=len(h),
                    baseline=len(v),
                    gained=len(h - v),
                    lost=len(v - h),
                    paired_p_unadjusted=p,
                    mean_delta_gap=mean(
                        float(x[i]["gap_change"]) - float(y[i]["gap_change"])
                        for i in cohort
                    ),
                    gained_items="|".join(sorted(h - v)),
                    lost_items="|".join(sorted(v - h)),
                )
            )
with (out / "paired.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
