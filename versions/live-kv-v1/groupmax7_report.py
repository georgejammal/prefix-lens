"""Check selection by traversing readouts in descending logit order, then pair all trials."""

from collections import Counter
from pathlib import Path
import csv
import json

ROOT = Path(__file__).resolve().parents[2] / "outputs/live-kv-v1"
OUT = ROOT / "qwen-groupmax7"
SCALES = (0.5, 1.0, 2.0, 4.0)


def write(name, rows):
    with (OUT / (name + ".csv")).open("w", newline="") as file:
        w = csv.DictWriter(file, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def run():
    OUT.mkdir(exist_ok=True)
    with (ROOT / "qwen-selectors/prompts.csv").open() as f:
        prior = {
            (r["method"], r["item"], float(r["scale"])): r for r in csv.DictReader(f)
        }
    with (ROOT / "qwen-maxlogit7/prompt-ranks.csv").open() as f:
        global_run = {(r["item"], float(r["strength"])): r for r in csv.DictReader(f)}
    ids = {i for m, i, s in prior if m == "vanilla"}
    assert len(ids) == 67
    peaks = []
    details = []
    seen = set()
    ties = 0
    changed = 0
    counts = Counter()
    for path in sorted((ROOT / "qwen/groupmax7-swap-v1").glob("*.json")):
        d = json.loads(path.read_text())
        item = d["item"]
        seen.add(item)
        bank = json.loads((ROOT / "qwen/selector-swap-v1" / path.name).read_text())
        assert bank["item"] == item and bank["source"] == d["source"]
        lists = [[l] for l in range(8, 57, 8)] + [x[:2] for x in bank["coords"]]
        scores = bank["raw_logits"]
        assert len(lists) == len(scores) == 1000
        order = sorted(range(len(scores)), key=lambda j: -scores[j])
        for method in ("current_first", "attention_first"):
            picked = {}
            for j in order:
                pair = lists[j]
                if method == "attention_first":
                    pair = pair[::-1]
                for l in pair:
                    picked.setdefault(l, j)
            assert len(picked) == 63
            # Take the earliest occurrence of each depth group in descending logit order.
            winners = {}
            for layer in picked:
                winners.setdefault(layer // 9, layer)
            assert [winners[i] for i in range(7)] == d["groups"][method]
            if method == "current_first":
                for group, l in winners.items():
                    vals = [scores[picked[i]] for i in range(9 * group, 9 * group + 9)]
                    assert scores[picked[l]] == max(vals)
                    ties += vals.count(max(vals)) > 1
                counts.update(winners.values())
                for k, (l, j) in enumerate(picked.items(), 1):
                    p = d["peaks"][l]
                    assert (p["layer"], p["logit"], p["list_id"]) == (
                        l,
                        scores[j],
                        j + 1,
                    )
                    peaks.append(
                        dict(
                            item=item,
                            source=d["source"],
                            global_order=k,
                            group=l // 9 + 1,
                            selected=l == winners[l // 9],
                            layer=l,
                            peak_logit=scores[j],
                            readout=j + 1,
                            current_layer=lists[j][0],
                            attention_layer=lists[j][1] if j >= 7 else "",
                            lag=bank["coords"][j - 7][2] if j >= 7 else "",
                            concept_rank=bank["ranks"][j],
                        )
                    )
        diff = d["groups"]["current_first"] != d["groups"]["attention_first"]
        changed += diff
        by = {(r["method"], r["scale"]): r for r in d["rows"]}
        assert len(by) == len(d["rows"]) == (8 if diff else 4)
        for s in SCALES:
            primary = by["current_first", s]
            alt = by["attention_first", s] if diff else primary
            base = prior["vanilla", item, s]
            old = global_run[item, s]
            assert (
                int(old["prior_rank"]) == primary["prior"]
                and old["vanilla"] == base["edited_swap_rank"]
            )
            for r in (primary, alt):
                assert r["positions"] == bank["length"] - 1 == int(base["n_positions"])
                assert r["prior"] == int(base["clean_swap_rank"])
                assert (
                    len(set(r["layers"])) == 7
                    and sorted(r["layers"]) == d["groups"][r["method"]]
                )
            details.append(
                dict(
                    item=item,
                    source=d["source"],
                    strength=s,
                    positions=primary["positions"],
                    prior_rank=primary["prior"],
                    vanilla=int(base["edited_swap_rank"]),
                    seven_readouts=int(
                        prior["all_high_logit", item, s]["edited_swap_rank"]
                    ),
                    global_layers=int(old["seven_layers"]),
                    grouped_layers=primary["rank"],
                    attention_tiebreak=alt["rank"],
                    layers=primary["layers"],
                    alt_layers=alt["layers"],
                    next_token=primary["next_token"],
                )
            )
    assert seen == ids and len(details) == 268 and ties == 15 and changed == 11
    print("Most frequent layers", counts.most_common(10))
    summary = []
    for key in [
        "vanilla",
        "seven_readouts",
        "global_layers",
        "grouped_layers",
        "attention_tiebreak",
    ]:
        for s in SCALES:
            rows = [r for r in details if r["strength"] == s]
            wins = {r["item"] for r in rows if r[key] == 1}
            base = {r["item"] for r in rows if r["vanilla"] == 1}
            previous = {r["item"] for r in rows if r["global_layers"] == 1}
            five = [r for r in rows if r["prior_rank"] > 5]
            h5 = sum(r[key] <= 5 for r in five)
            assert len(five) == 58 and len(rows) == 67
            summary.append(
                dict(
                    method=key,
                    strength=s,
                    top1=len(wins),
                    eligible1=67,
                    pct1=round(100 * len(wins) / 67, 2),
                    top5=h5,
                    eligible5=58,
                    pct5=round(100 * h5 / 58, 2),
                    gained_vs_vanilla=len(wins - base),
                    lost_vs_vanilla=len(base - wins),
                    gained_vs_global=len(wins - previous),
                    lost_vs_global=len(previous - wins),
                )
            )
    for s in SCALES:
        print(
            "Tie-break changes",
            s,
            [
                (r["item"], r["grouped_layers"], r["attention_tiebreak"])
                for r in details
                if r["strength"] == s
                and (r["grouped_layers"] == 1) != (r["attention_tiebreak"] == 1)
            ],
        )
    write("results", summary)
    write("prompt-ranks", details)
    write("layer-logits", peaks)


if __name__ == "__main__":
    run()
