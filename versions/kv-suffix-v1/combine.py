"""Cross-check the repeated strength-3 baseline and build a paired combined sweep."""

from pathlib import Path
import csv, json
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[2] / "outputs"
OUT = ROOT / "kv-suffix-v1"
data = defaultdict(dict)


def read(group):
    with (ROOT / ("kv-" + group + "-v1") / "trials.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (OUT / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


checks = []
for p in sorted((OUT / "qwen").glob("???.json")):
    d = json.loads(p.read_bytes())
    vanilla = next(
        x for x in d["rows"] if x["strength"] == 3 and x["method"] == "vanilla"
    )
    assert len(d["checks"]) == 2
    assert len([x for x in d["rows"] if x["strength"] == 3]) == 49
    for label, other in d["checks"].items():
        checks.append(
            dict(
                item=d["name"],
                runner=label,
                rank=vanilla["swap_rank"],
                repeat_rank=other["swap_rank"],
                top1_agrees=(vanilla["swap_rank"] == 1) == (other["swap_rank"] == 1),
                top5_agrees=(vanilla["swap_rank"] <= 5) == (other["swap_rank"] <= 5),
            )
        )
save("checks.csv", checks)
trial = read("suffix")
names = {r["item"] for r in trial}
for label in ("allhits", "producer", "suffix"):
    rows = read(label) if label != "suffix" else trial
    for x in rows:
        if x["item"] in names:
            key = (label, x["method"], float(x["strength"]))
            assert x["item"] not in data[key]
            data[key][x["item"]] = x
results = []
for (label, m, s), a in sorted(data.items()):
    assert set(a) == names
    base = data[label, "vanilla", s]
    row = dict(run=label, method=m, strength=s)
    for k in (1, 5):
        cohort = {i for i in names if k == 1 or a[i]["top5_eligible"] == "True"}
        hits, ref = [
            {i for i in cohort if int(bank[i]["swap_rank"]) <= k} for bank in (a, base)
        ]
        row.update(
            {
                f"top{k}_{key}": value
                for key, value in dict(
                    hits=len(hits),
                    n=len(cohort),
                    pct=round(100 * len(hits) / len(cohort), 2) if cohort else "",
                    vanilla=len(ref),
                    gains=len(hits - ref),
                    losses=len(ref - hits),
                ).items()
            }
        )
    results.append(row)
assert len(results) == 406
save("combined.csv", results)
print(
    len(names),
    "matched prompts,",
    len(results),
    "settings including repeat baselines,",
    sum(not x["top1_agrees"] for x in checks),
    "strength-3 baseline disagreements",
)
