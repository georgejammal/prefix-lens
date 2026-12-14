"""Summarize completed methods with paired, prompt-level stratified bootstrap intervals."""

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ARMS = ("layer", "time", "cross", "prefix", "joint")
BUDGETS = (7, 20, 50, 100)


def aggregate(folder, n_boot=10000):
    results = []
    for model in ("qwen", "olmo"):
        src = folder / model
        with (src / "scores.csv").open() as f:
            reference = {
                (r["method"], r["arm"], int(r["budget"])): float(r["recall10"])
                for r in csv.DictReader(f)
                if r["task"] == "macro" and r["subset"] == "all"
            }
        prompts = defaultdict(lambda: defaultdict(list))
        with (src / "targets.csv").open() as f:
            for r in csv.DictReader(f):
                prompts[r["method"]][(r["task"], int(r["index"]))].append(r)
        # Same resampling weights across algorithms, budgets and source masks.
        keys = sorted(next(iter(prompts.values())))
        assert len(keys) == {"qwen": 329, "olmo": 227}[model]
        tasks = sorted({k[0] for k in keys})
        assert len(tasks) == 5
        rng = np.random.default_rng(27409)
        weights = np.zeros((n_boot + 1, len(keys)), dtype=np.float64)
        for t in tasks:
            ix = [i for i, k in enumerate(keys) if k[0] == t]
            p = np.full(len(ix), 1.0 / len(ix))
            weights[0, ix] = p / len(tasks)
            weights[1:, ix] = rng.multinomial(len(ix), p, size=n_boot) / (
                len(ix) * len(tasks)
            )
        assert np.allclose(weights.sum(axis=1), 1.0)
        for method, by_prompt in prompts.items():
            assert sorted(by_prompt) == keys
            design = []
            for key in keys:
                target_hit = []
                for r in by_prompt[key]:
                    hit = [int(r["baseline"])]
                    for budget in BUDGETS:
                        hit.extend(
                            int(0 < int(r[arm + "_first_list"]) <= budget)
                            for arm in ARMS
                        )
                    target_hit.append(hit)
                design.append(np.mean(target_hit, axis=0))
            draws = 100 * (weights @ np.asarray(design))
            for b, budget in enumerate(BUDGETS):
                scores = {"vanilla7": draws[:, 0]}
                for j, arm in enumerate(ARMS):
                    scores[arm] = draws[:, 1 + len(ARMS) * b + j]
                    assert np.isclose(scores[arm][0], reference[method, arm, budget])
                for prior, after in [("vanilla7", a) for a in ARMS] + [
                    ("time", "cross"),
                    ("time", "prefix"),
                    ("layer", "joint"),
                    ("cross", "prefix"),
                    ("prefix", "joint"),
                ]:
                    d = scores[after] - scores[prior]
                    lo, hi = np.percentile(d[1:], [2.5, 97.5])
                    results.append(
                        {
                            "model": model,
                            "method": method,
                            "budget": budget,
                            "reference": prior,
                            "variant": after,
                            "reference_recall10": round(scores[prior][0], 4),
                            "recall10": round(scores[after][0], 4),
                            "gain_pp": round(d[0], 4),
                            "paired_low_pp": round(lo, 4),
                            "paired_high_pp": round(hi, 4),
                        }
                    )
    with (folder / "paired-macro.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    for r in results:
        if r["budget"] == 100 and r["reference"] == "time" and r["variant"] == "cross":
            print(r)


if __name__ == "__main__":
    aggregate(Path(sys.argv[1]))
