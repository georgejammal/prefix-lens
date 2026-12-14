"""Validate layer choices independently of the GPU worker. Report matched results."""

from collections import defaultdict
import csv
import json
from pathlib import Path
import statistics as stats
from math import comb

root = Path(__file__).resolve().parents[2] / "outputs/live-kv-v1"
out = root / "qwen-selectors"
out.mkdir(exist_ok=True)
scales = (0.5, 1.0, 2.0, 4.0)
baselines = {
    "jpp-vanilla-start1": "vanilla",
    "jpp-selected-start1": "one_pair",
    "jpp-union-start1": "seven_plus_pair",
}


def write(name, rows):
    with (out / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def evaluate():
    by = defaultdict(dict)
    with (root / "qwen-direct-prompts.csv").open() as f:
        for r in csv.DictReader(f):
            if r["lens"] in baselines and r["clean_baseline_word_rank"] == "1":
                by[baselines[r["lens"]], float(r["scale"])][r["item"]] = (
                    int(r["success_word_rank"]),
                    int(r["clean_success_word_rank"]),
                    json.loads(r["layers"]),
                    int(r["positions"]),
                )
    eligible = set(by["vanilla", 1.0])
    assert len(eligible) == 67
    pair_records = []
    selections = []
    diffs = [0, 0]
    for path in sorted((root / "qwen" / "selector-swap-v1").glob("*.json")):
        item = json.loads(path.read_text())
        name = item["item"]
        assert name in eligible
        prev = json.loads((root / "qwen" / "swap" / path.name).read_text())
        assert name == prev["name"]
        archived = prev["selected"]["jpp"]["clean_ranks"]
        ranks = item["ranks"]
        scores = item["raw_logits"]
        layers = [[i] for i in range(8, 57, 8)] + [c[:2] for c in item["coords"]]
        assert len(scores) == len(layers) == len(ranks) == len(archived) == 1000
        diffs[0] += sum(x != y for x, y in zip(archived, ranks))
        diffs[1] += sum((x <= 10) != (y <= 10) for x, y in zip(archived, ranks))
        for pool, start in [("all", 0), ("pairs", 7)]:
            p = item["plans"][pool]
            successful = [j for j in range(start, 1000) if archived[j] <= 10]
            seen = [l for j in successful for l in dict.fromkeys(layers[j])]
            order = sorted(set(seen), key=lambda l: (-seen.count(l), seen.index(l)))
            assert sorted(order[:7]) == p["frequent"]
            choices = sorted(range(start, 1000), key=lambda j: (-scores[j], j))
            best = choices[:7]
            assert [j + 1 for j in best] == p["top_lists"]
            assert sorted({l for j in best for l in layers[j]}) == p["high_logit"]
            if pool == "all":
                for j in best:
                    pair_records.append(
                        dict(
                            item=name,
                            source=item["source"],
                            list_id=j + 1,
                            raw_logit=scores[j],
                            concept_rank=ranks[j],
                            current_layer=layers[j][0],
                            attention_layer=layers[j][1] if j >= 7 else "",
                            lag=item["coords"][j - 7][2] if j >= 7 else "",
                        )
                    )
            selections.append(
                dict(
                    item=name,
                    source=item["source"],
                    pool=pool,
                    top10_readouts=len(successful),
                    frequent_layers=p["frequent"],
                    vote_counts=p["vote_counts"],
                    frequency_tie=len(order) > 7
                    and seen.count(order[6]) == seen.count(order[7]),
                    top_logit_lists=p["top_lists"],
                    high_logit_layers=p["high_logit"],
                    n_layers=len(p["high_logit"]),
                    logit_tie=scores[choices[6]] == scores[choices[7]],
                    top10_among_seven=sum(ranks[j] <= 10 for j in best),
                )
            )
        for r in item["rows"]:
            for label in r["names"]:
                pool, method = label.split("_", 1)
                assert r["layers"] == item["plans"][pool][method]
                assert r["positions"] == item["length"] - 1 and r["before"] == 1
                assert name not in by[label, r["scale"]]
                by[label, r["scale"]][name] = (
                    r["rank"],
                    r["prior"],
                    r["layers"],
                    r["positions"],
                )
    print("Changed ranks, changed top-10 flags:", diffs)
    assert len(by) == 28 and len(pair_records) == 67 * 7
    summary = []
    detail = []
    for (label, s), group in by.items():
        assert set(group) == eligible
        base = by["vanilla", s]
        for n, (rank, prior, layers, count) in group.items():
            assert (prior, count) == (base[n][1], base[n][3])
            detail.append(
                dict(
                    method=label,
                    scale=s,
                    item=n,
                    layers=layers,
                    n_positions=count,
                    clean_swap_rank=prior,
                    edited_swap_rank=rank,
                    vanilla_swap_rank=base[n][0],
                )
            )
        lens = [len(r[2]) for r in group.values()]
        wins = {n for n, r in group.items() if r[0] == 1}
        baseline = {n for n, r in base.items() if r[0] == 1}
        better = len(wins - baseline)
        worse = len(baseline - wins)
        # Two-sided exact paired test at this individual strength, before any sweep correction.
        k = better + worse
        p = min(1.0, 2 * sum(comb(k, j) for j in range(min(better, worse) + 1)) / 2**k)
        subset = [r[0] for r in group.values() if r[1] > 5]
        assert len(subset) == 58
        h5 = sum(x <= 5 for x in subset)
        summary.append(
            dict(
                method=label,
                scale=s,
                top1=len(wins),
                n1=len(group),
                top1_pct=round(len(wins) * 100 / 67, 2),
                top5=h5,
                n5=len(subset),
                top5_pct=round(100 * h5 / 58, 2),
                gained_vs_vanilla=better,
                lost_vs_vanilla=worse,
                paired_p_unadjusted=round(p, 6),
                mean_layers=round(stats.mean(lens), 2),
                median_layers=stats.median(lens),
                min_layers=min(lens),
                max_layers=max(lens),
            )
        )
    for label in ["all_frequent", "all_high_logit"]:
        print(
            label,
            "changed layer sets excluding singles",
            sum(
                by[label, 1.0][n][2] != by[label.replace("all", "pairs"), 1.0][n][2]
                for n in eligible
            ),
        )
    print(
        "top 10 among seven",
        sum(r["concept_rank"] <= 10 for r in pair_records),
        "singletons",
        sum(r["list_id"] <= 7 for r in pair_records),
    )
    print(
        "ties at 7", sum(row["logit_tie"] for row in selections if row["pool"] == "all")
    )
    write("results", summary)
    write("prompts", detail)
    write("top-seven-logits", pair_records)
    write("layer-selection", selections)


if __name__ == "__main__":
    evaluate()
