"""Report the high-strength sweep alongside the earlier results, preserving cohorts."""

import csv, json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

root = Path(__file__).resolve().parents[2] / "outputs"
out = root / "kv-strength-v1"


def load(folder):
    with (root / folder / "trials.csv").open() as f:
        return list(csv.DictReader(f))


low = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)
high = (5.0, 6.0, 8.0, 10.0, 12.0)
budgets = ["5", "10", "20", "50", "all"]
data = defaultdict(dict)
new = load(out.name)
names = {r["item"] for r in new}
assert len(names) == 67 and len(new) == 7035
for tag in ("kv-top-sites-v1", "kv-producer-v1", "kv-suffix-v1", out.name):
    for r in new if tag == out.name else load(tag):
        s = float(r["strength"])
        m = r["method"]
        if tag in ("kv-producer-v1", "kv-suffix-v1"):
            if m not in ("output_local", "producer_local"):
                continue
            m = m.replace("local", "all")
        assert r["item"] in names and r["item"] not in data[m, s]
        data[m, s][r["item"]] = r
base = data["vanilla", 5.0]


def successes(m, s, k):
    group = data[m, s]
    assert group.keys() == names
    assert all(
        x["clean_original"] == "1" and x["top5_eligible"] == base[i]["top5_eligible"]
        for i, x in group.items()
    )
    return {
        i
        for i, x in group.items()
        if int(x["swap_rank"]) <= k and (k == 1 or x["top5_eligible"] == "True")
    }


def count(m, s, k=1):
    return len(successes(m, s, k))


def tag(m):
    if m == "vanilla":
        return "Vanilla J++"
    return (
        m.replace("random_", "Random ")
        .replace("producer_", "Input ")
        .replace("output_", "Output ")
        .replace("all", "uncapped")
    )


def nsites(x):
    return int(x.get("sites", x["n_edges"]))


def pct(n):
    return f"{100 * n / 67:.2f}%"


disagreements = 0
for p in sorted((out / "qwen").glob("???.json")):
    d = json.loads(p.read_bytes())
    prev = json.loads((root / "kv-top-sites-v1/qwen" / p.name).read_bytes())
    assert d["frozen"] == prev["frozen"]
    plan = d["plan"]
    plan["random_edges"] = plan["random_edges"][:50]
    assert plan == prev["plan"]
    for s in high:
        for family in ("output", "producer"):
            for budget in budgets:
                m = f"{family}_{budget}"
                row = data[m, s][d["name"]]
                rand = data["random_" + m, s][d["name"]]
                b = len(plan["edges"]) if budget == "all" else int(budget)
                assert nsites(row) == nsites(rand) == min(len(plan["edges"]), b)
                if b >= len(plan["edges"]):
                    for key in (m, "random_" + m):
                        original = data[key.rsplit("_", 1)[0] + "_all", s][d["name"]]
                        disagreements += int(
                            data[key, s][d["name"]]["swap_rank"]
                            != original["swap_rank"]
                        )
print("Rank differences for identical site sets within a batch:", disagreements)
methods = ["vanilla"] + [k + "_" + b for k in ("output", "producer") for b in budgets]
lines = [
    "# Qwen3.6-27B · Intermediate swaps",
    "",
    "The sweep uses 67 clean-correct prompts and 58 eligible top-5 prompts. **Output** edits the residual after block j at the earlier token p. **Input** edits the preceding block output, which feeds the key and value projections. Sites are ordered by the best original-concept rank among 1,000 pairs, then by first occurrence. Each cap uses the smaller of the requested count and the number of qualifying sites. Random controls sample distinct earlier sites from the same bank, matching count and strength. Realized norms may differ.",
    "",
    "## New top-1 results out of 67",
    "",
    "Each entry gives selected / random successes at the same strength. Vanilla edits all noninitial positions in seven fixed layers.",
    "",
    "| Intervention | 5 | 6 | 8 | 10 | 12 |",
    "|---|---:|---:|---:|---:|---:|",
]
for m in methods:
    scores = [
        str(count(m, s))
        if m == "vanilla"
        else f"{count(m, s)} / {count('random_' + m, s)}"
        for s in high
    ]
    lines.append("| " + tag(m) + " | " + " | ".join(scores) + " |")
lines += [
    "",
    "## Best top-1 strength across both sweeps",
    "",
    "Smallest strength breaks a tie. The same prompts were used for choosing and reporting strengths. These are exploratory results. Each top-5 count uses the chosen top-1 strength. Uncapped results through 4 come from the earlier all-site runs.",
    "",
    "| Intervention | Mean locations | Strength | Top-1 | Rate | Top-5 | Median edit L2 |",
    "|---|---:|---:|---:|---:|---:|---:|",
]
rows = []
for m in methods:
    for s in low + high:
        a = data[m, s]
        r = dict(
            method=m,
            strength=s,
            mean_sites=mean(nsites(x) for x in a.values()),
            top1=count(m, s),
            top5=count(m, s, 5),
            vanilla_top1=count("vanilla", s),
            vanilla_top5=count("vanilla", s, 5),
            median_l2=median(float(x["residual_realized"]) for x in a.values()),
        )
        for k in (1, 5):
            r["random_top" + str(k)] = (
                count("random_" + m, s, k) if ("random_" + m, s) in data else ""
            )
        rows.append(r)
    best = max([x for x in rows if x["method"] == m], key=lambda x: x["top1"])
    lines.append(
        f"| {tag(m)} | {best['mean_sites']:.1f} | {best['strength']:g} | {best['top1']}/67 | {pct(best['top1'])} | {best['top5']}/58 | {best['median_l2']:.2f} |"
    )
lines += [
    "",
    "[Combined grid](combined.csv) · [High strengths](summary.csv) · [Random comparisons](random-controls.csv) · [All new prompt ranks](trials.csv)",
]
with (out / "combined.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
(out / "README.md").write_text("\n".join(lines) + "\n")
