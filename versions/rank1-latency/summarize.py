"""Validate every measured winner, then summarize paired per-query latencies."""

import csv
import json
from math import isfinite
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "rank1-latency"
JOBS = {"qwen": "1413059", "olmo": "1413057"}


def summarize(kind, job):
    folder = OUT / kind / job
    hw = json.loads((folder / "hardware.json").read_text())
    assert hw["job"] == job and hw["model"] == kind
    with (ROOT / "prefix-lens/results/target-ranks.csv").open() as file:
        expected = {
            (r["task"], r["item"], r["target"]): int(r["prefix"])
            for r in csv.DictReader(file)
            if r["model"] == kind
        }
    trials = [
        json.loads(line) for line in (folder / "trials.jsonl").read_text().splitlines()
    ]
    keys = {(row["task"], row["item"], row["target"]) for row in trials}
    assert keys == set(expected) and len(trials) == len(keys)
    stats = {
        "hardware": hw,
        "prompts": len({row["index"] for row in trials}),
        "queries": len(trials),
        "same_winners": 0,
        "same_as_archived": 0,
        "stopped_before_six": 0,
    }
    for row in trials:
        full, early = (row["winners"][name] for name in ("full", "early"))
        assert all(early[k] == full[k] for k in ("rank", "sites", "weights"))
        assert full["weights"] == [1 / len(full["sites"])] * len(full["sites"])
        assert early["candidates"] <= full["candidates"]
        stats["same_winners"] += 1
        if early["candidates"] < full["candidates"]:
            assert early["rank"] == 1 and len(early["sites"]) < 6
            stats["stopped_before_six"] += 1
        key = (row["task"], row["item"], row["target"])
        assert row["archive"]["rank"] == expected[key]
        if all(full[k] == row["archive"][k] for k in ("rank", "sites")):
            stats["same_as_archived"] += 1
        else:
            print("Replay differs from archive", kind, key, row["archive"], full)

    for metric in ("total_ms", "search_ms"):
        latencies = {}
        for mode in ("full", "early"):
            latencies[mode] = []
            for row in trials:
                values = [t[metric] for t in row["timings"][mode]]
                assert len(values) == hw["repeats"] and all(
                    isfinite(t) and t > 0 for t in values
                )
                latencies[mode].append(mean(values))
        deltas = [
            a - b for a, b in zip(latencies["full"], latencies["early"], strict=True)
        ]
        stats[metric] = {}
        for name, fn in (("mean", mean), ("median", median)):
            full, early = fn(latencies["full"]), fn(latencies["early"])
            stats[metric][name] = {
                "full": full,
                "early": early,
                "reduction_pct": 100 * (1 - early / full),
                "paired_saving_ms": fn(deltas),
            }
    for mode in ("full", "early"):
        counts = [r["winners"][mode]["candidates"] for r in trials]
        stats[mode + "_candidates"] = {"mean": mean(counts), "median": median(counts)}
    return stats


if __name__ == "__main__":
    results = {m: summarize(m, j) for m, j in JOBS.items()}
    summary = json.dumps(results, indent=2)
    print(summary)
    (OUT / "summary.json").write_text(summary + "\n")
