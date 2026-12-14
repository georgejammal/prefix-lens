"""Validate and summarize matched swaps using independent saved selectors and clean ranks."""

import csv
from pathlib import Path
import json
from collections import defaultdict
from statistics import mean
from math import comb

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "outputs/live-kv-v1"
OUT = BASE / "qwen-layer-types"
METHODS = ("fixed_linear", "fixed_full", "frequency_linear", "frequency_full")
SCALES = (0.5, 1.0, 2.0, 4.0)


def write(name, rows):
    with (OUT / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def load():
    config = json.loads((ROOT / "work/q27tok/config.json").read_text())["text_config"][
        "layer_types"
    ]
    with (BASE / "qwen-direct-prompts.csv").open() as f:
        ref = {
            (r["item"], float(r["scale"])): r
            for r in csv.DictReader(f)
            if r["lens"] == "jpp-vanilla-start1"
            and r["clean_baseline_word_rank"] == "1"
        }
    with (BASE / "qwen-selectors/layer-selection.csv").open() as f:
        votes = {
            r["item"]: json.loads(r["vote_counts"])
            for r in csv.DictReader(f)
            if r["pool"] == "all"
        }
    assert len(ref) == 268 and len(votes) == 67
    data = defaultdict(dict)
    details = []
    picks = []
    filled = set()
    changes = []
    for file in sorted((BASE / "qwen/type-swap-v1").glob("*.json")):
        d = json.loads(file.read_text())
        item = d["item"]
        bank = json.loads((BASE / "qwen/selector-swap-v1" / file.name).read_text())
        assert (
            d["index"] == bank["index"]
            and bank["item"] == item
            and len(d["rows"]) == 16
        )
        count = dict(votes[item])
        assert d["votes"] == [count.get(i, 0) for i in range(63)]
        order = list(
            dict.fromkeys(
                list(count)
                + list(range(8, 57, 8))
                + [l for x in bank["coords"] for l in x[:2]]
            )
        )
        for method, band in d["groups"].items():
            typ = method.split("_")[1] + "_attention"
            fixed = method.startswith("fixed")
            ranked = [l for l in order if config[l] == typ]
            if fixed:
                expected = list(
                    range(8, 57, 8) if typ == "linear_attention" else range(7, 56, 8)
                )
            else:
                expected = sorted(ranked[:7])
            assert (
                sorted(band) == expected
                and len(set(band)) == 7
                and all(config[l] == typ for l in band)
            )
            unvoted = [l for l in band if l not in count] if not fixed else []
            if unvoted:
                filled.add(item)
            picks.append(
                dict(
                    item=item,
                    source=d["source"],
                    method=method,
                    layers=band,
                    votes_at_selected_layers=[count.get(l, 0) for l in band],
                    zero_vote_fill=unvoted,
                    positive_layers=sum(l in count for l in ranked),
                    vote_tie_for_seventh=(
                        not fixed and count.get(ranked[6], 0) == count.get(ranked[7], 0)
                    ),
                )
            )
        for r in d["rows"]:
            method = r["method"]
            s = r["scale"]
            assert (
                method in METHODS and s in SCALES and r["layers"] == d["groups"][method]
            )
            old = ref[item, s]
            assert int(old["positions"]) == r["positions"] == bank["length"] - 1
            assert r["prior"] == int(old["clean_success_word_rank"])
            if method == "fixed_linear" and r["rank"] != int(old["success_word_rank"]):
                changes.append((item, s, r["rank"], old["success_word_rank"]))
            assert item not in data[method, s]
            data[method, s][item] = r
            details.append(dict(item=item, source=d["source"], **r))
    assert set(votes) == {i for i, s in ref}
    assert len(data) == 16 and all(set(rs) == set(votes) for rs in data.values())
    assert len(filled) == 3
    print("Baseline rank changes vs previous direct runner:", changes)
    print("Fill required:", sorted(filled))
    write("per-prompt", details)
    write("selected-layers", picks)
    return data, set(votes), filled


def run():
    OUT.mkdir(exist_ok=True)
    data, names, filled = load()
    tables = []
    comparisons = []
    for scope, cohort in [("all", names), ("no_fill", names - filled)]:
        allowed5 = {i for i in cohort if data["fixed_linear", 1.0][i]["prior"] > 5}
        if scope == "all":
            assert len(allowed5) == 58
        for method in METHODS:
            for s in SCALES:
                rows = data[method, s]
                hit1 = sum(rows[i]["rank"] == 1 for i in cohort)
                hit5 = sum(rows[i]["rank"] <= 5 for i in allowed5)
                tables.append(
                    dict(
                        scope=scope,
                        method=method,
                        strength=s,
                        top1=hit1,
                        n1=len(cohort),
                        top1_pct=round(100 * hit1 / len(cohort), 2),
                        top5=hit5,
                        n5=len(allowed5),
                        top5_pct=round(100 * hit5 / len(allowed5), 2),
                        mean_layer=round(
                            mean(l for i in cohort for l in rows[i]["layers"]), 2
                        ),
                    )
                )
        for a, b in [
            ("fixed_full", "fixed_linear"),
            ("frequency_full", "frequency_linear"),
            ("frequency_full", "fixed_full"),
            ("frequency_linear", "fixed_linear"),
            ("frequency_full", "fixed_linear"),
        ]:
            for s in SCALES:
                hit = lambda arm: {i for i in cohort if data[arm, s][i]["rank"] == 1}
                left, right = hit(a), hit(b)
                gained, lost = left - right, right - left
                n = len(gained) + len(lost)
                p = min(
                    1.0,
                    2
                    * sum(comb(n, j) for j in range(min(len(gained), len(lost)) + 1))
                    / 2**n,
                )
                comparisons.append(
                    dict(
                        scope=scope,
                        method=a,
                        reference=b,
                        strength=s,
                        both=len(left & right),
                        gained=len(gained),
                        lost=len(lost),
                        neither=len(cohort - left - right),
                        paired_p_unadjusted=round(p, 6),
                        gained_prompts="|".join(sorted(gained)),
                        lost_prompts="|".join(sorted(lost)),
                    )
                )
    write("results", tables)
    write("paired", comparisons)
    for scope in ("all", "no_fill"):
        for method in METHODS:
            rows = [r for r in tables if r["scope"] == scope and r["method"] == method]
            print(
                scope,
                method,
                [r["top1"] for r in rows],
                max(rows, key=lambda r: r["top1"]),
            )


if __name__ == "__main__":
    run()
