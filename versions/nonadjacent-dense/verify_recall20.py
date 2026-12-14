"""Rebuild the recall table from saved per-target ranks and audit old cutoffs."""

import csv
import gzip
import json
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import mean


OUTPUTS = Path(__file__).resolve().parents[2] / "outputs"
DEST = OUTPUTS / "Recall-at-20" / "nonadjacent"
BASE = "best_rank_capped_21_N"


def metrics(rows, column, cutoff):
    items = defaultdict(list)
    for row in rows:
        items[row["task"], row["item"]].append(int(row[column]) <= cutoff)
    tasks = defaultdict(list)
    for (task, _), hits in items.items():
        tasks[task].append(mean(hits))
    scores = {task: 100 * mean(values) for task, values in tasks.items()}
    assert len(scores) == 5
    return {"macro": mean(scores.values()), **scores}


def main():
    with gzip.open(OUTPUTS / "J++-depth-interpolation/target-ranks.csv.gz", "rt") as f:
        qwen = defaultdict(list)
        for row in csv.DictReader(f):
            row["task"] = row["eval"]
            qwen[row["lens"], row["scheme"]].append(row)
    gathered = {}
    for p in sorted(DEST.glob("*/*/*/summary.json")):
        model, lens, grid, _ = p.relative_to(DEST).parts
        data = json.loads(p.read_text())
        with (p.parent / "targets.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert (
            len(rows)
            == len({(r["task"], r["item"], r["intermediate"]) for r in rows})
            == data["targets"]
        )
        assert len({(r["task"], r["item"]) for r in rows}) == data["items"]
        for n_str, record in data["results"].items():
            n = int(n_str)
            column = BASE + n_str
            assert all(
                1 <= int(row[column]) <= int(row[BASE + "0"]) <= 21 for row in rows
            )
            if grid.startswith("N"):
                old = json.loads(
                    (
                        OUTPUTS
                        / "Nonadjacent-interpolation"
                        / model
                        / grid
                        / "summary.json"
                    ).read_text()
                )
                ref = old["with_interpolation" if n else "real_layers_only"]
            elif model == "olmo":
                old = json.loads(
                    (
                        OUTPUTS
                        / "OLMo-depth-and-Hessian/interpolation"
                        / lens
                        / "summary.json"
                    ).read_text()
                )
                ref = old["results"][f"nonadjacent-{n}" if n else "all"]
            else:
                prev = qwen[lens, f"shuffled-{n}" if n else "all"]
                ref = {}
                for k in (5, 10):
                    scores = metrics(prev, "best_rank_capped_11", k)
                    macro = scores.pop("macro")
                    ref[str(k)] = {"macro": macro, "per_task": scores}
            for k in (5, 10, 20):
                scores = metrics(rows, column, k)
                reported = record["scores"][str(k)]
                assert isclose(reported["macro"], scores["macro"], abs_tol=1e-8)
                assert reported["hits"] == sum(int(row[column]) <= k for row in rows)
                assert all(
                    isclose(reported["per_task"][t], scores[t], abs_tol=1e-8)
                    for t in reported["per_task"]
                )
                for task, value in scores.items():
                    archived = ""
                    if k != 20:
                        archived = (
                            ref[str(k)]["macro"]
                            if task == "macro"
                            else ref[str(k)]["per_task"][task]
                        )
                    entry = (
                        model,
                        lens,
                        n,
                        record["positions"],
                        task,
                        k,
                        value,
                        archived,
                    )
                    key = model, lens, n, task, k
                    if key in gathered:
                        assert isclose(gathered[key][6], value, abs_tol=1e-8), key
                    gathered[key] = entry
    expected = {
        ("qwen", "J++"): {0, 1, 2, 5, 100, 200, 1000},
        ("qwen", "Logit"): {0, 1, 2, 5},
        ("qwen", "Tuned"): {0, 1, 2, 5},
        ("olmo", "J++"): {0, 1, 5, 100},
        ("olmo", "Tuned"): {0, 1, 5, 100},
        ("olmo", "Logit"): {0, 1, 5, 10, 50, 100, 200, 1000},
    }
    seen = defaultdict(set)
    for model, lens, n, _, _ in gathered:
        seen[model, lens].add(n)
    assert seen == expected, seen
    with (DEST / "recall-by-task.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "model",
                "lens",
                "points_per_pair",
                "readout_positions",
                "task",
                "cutoff",
                "recall_pct",
                "previous_recall_pct",
            ]
        )
        writer.writerows(gathered[key] for key in sorted(gathered))
    for (model, lens), sizes in expected.items():
        for n in (0, max(sizes)):
            print(model, lens, n, round(gathered[model, lens, n, "macro", 20][6], 4))


if __name__ == "__main__":
    main()
