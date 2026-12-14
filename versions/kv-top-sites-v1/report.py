"""Build an exploratory comparison from complete prompt sets only."""

import csv
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2] / "outputs"
OUT = ROOT / "kv-top-sites-v1"


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


rows = read(OUT / "summary.csv")
assert len(rows) == 136
assert all(x["top1_n"] == "67" and x["top5_n"] == "58" for x in rows)
ranks = read(OUT / "trials.csv")
assert len(ranks) == 67 * 136
old = read(ROOT / "kv-suffix-v1/trials.csv")
previous = read(ROOT / "kv-producer-v1/trials.csv")


def records(data, name, s):
    return {
        x["item"]: x for x in data if x["method"] == name and float(x["strength"]) == s
    }


def hits(d, k):
    return {
        i
        for i, v in d.items()
        if int(v["swap_rank"]) <= k and (k == 1 or v["top5_eligible"] == "True")
    }


def prior(m, s):
    return records(old if s == 3 else previous, m, s)


anchor = records(ranks, "vanilla", 3)
assert len(anchor) == 67


def validate(x):
    assert x.keys() == anchor.keys()
    assert all(
        v["top5_eligible"] == anchor[i]["top5_eligible"] and v["clean_original"] == "1"
        for i, v in x.items()
    )
    return x


for name in ("output", "producer"):
    for s in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0):
        validate(prior(name + "_local", s))
methods = ["vanilla"] + [
    k + "_" + str(b) for k in ("output", "producer") for b in (5, 10, 20, 50)
]
grid = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)
lines = [
    "# Qwen3.6-27B intermediate swaps with a cap on edited sites",
    "",
    "We reused 67 clean-correct prompts. The top-5 metric uses the 58 prompts where the alternative initially ranked below fifth. Each site is one layer at one earlier token. We kept the best source rank per site among the 1,000 sampled pairs, admitted ranks 1–10 and broke ties by the earliest qualifying occurrence of the best rank. The selection uses no replacement or edited answer.",
    "",
    "**Output** edits the residual after attention block j, including its MLP. **Input** edits the residual from block j−1 that supplies K and V before normalization. The control samples sites uniformly without replacement from distinct layer–position combinations in the same bank. It matches the number of sites and strength. The realized edit norms can differ.",
    "",
    "## Matched strength 3",
    "",
    "| Sites | Full cap | Top-1 / 67 | Random / 67 | Top-5 / 58 | Random / 58 | Median edit L2 |",
    "|---|---:|---:|---:|---:|---:|---:|",
]


def label(m):
    return (
        m.replace("output_", "Output ")
        .replace("producer_", "Input ")
        .replace("vanilla", "Vanilla J++")
    )


for m in methods:
    x = validate(records(ranks, m, 3))
    y = validate(records(ranks, "random_" + m, 3)) if m != "vanilla" else None
    full = sum(r["sites"] == r["budget"] for r in x.values())
    lines.append(
        f"| {label(m)} | {full if y else '—'} | {len(hits(x, 1))} | {len(hits(y, 1)) if y else '—'} | {len(hits(x, 5))} | {len(hits(y, 5)) if y else '—'} | {median(float(r['residual_realized']) for r in x.values()):.2f} |"
    )
for name in ("output", "producer"):
    x = validate(prior(name + "_local", 3))
    lines.append(
        f"| {label(name + '_uncapped')} (prior run) | — | {len(hits(x, 1))} | — | {len(hits(x, 5))} | — | {median(float(r['residual_realized']) for r in x.values()):.2f} |"
    )
lines += [
    "",
    "## Top-1 successes by strength out of 67",
    "",
    "| Intervention | " + " | ".join(str(s) for s in grid) + " |",
    "|---|" + "---:|" * len(grid),
]
for m in methods + ["output_local", "producer_local"]:
    counts = []
    for s in grid:
        data = validate(prior(m, s) if m.endswith("_local") else records(ranks, m, s))
        counts.append(len(hits(data, 1)))
    lines.append(
        "| "
        + label(m).replace("local", "uncapped (prior run)")
        + " | "
        + " | ".join(str(c) for c in counts)
        + " |"
    )
lines += [
    "",
    "These are in-sample comparisons. Strength tuning, ties and sampling can affect small differences. Individual locations can participate in many successful pairs, so the interventions do not identify what any single attention edge caused.",
    "",
    "[Complete sweep](summary.csv) · [Same-count controls](random-controls.csv) · [Prompt-level ranks](trials.csv) · [Code](../../work/kv-top-sites-v1/plans.py)",
]
(OUT / "README.md").write_text("\n".join(lines) + "\n")
