"""Read saved CSVs only. No model imports, downloads, checkpoint loads or fitting."""

import csv
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
TASKS = {"multihop", "multilingual", "typo", "association", "poetry"}
BUDGETS = (100, 200, 300, 500, 1000)


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def score(records, column):
    """One vote per prompt within a task, one vote per task in the final score."""
    hits = 0
    by_task = defaultdict(lambda: defaultdict(list))
    seen = set()
    for row in records:
        key = row["task"], row["index"], row["target"]
        assert key not in seen, key
        seen.add(key)
        rank = int(row[column])
        assert rank > 0
        hits += rank <= 10
        by_task[row["task"]][row["index"]].append(rank <= 10)
    assert set(by_task) == TASKS
    tasks = {
        t: 100 * mean(mean(x) for x in group.values()) for t, group in by_task.items()
    }
    return dict(
        tasks,
        macro=mean(tasks.values()),
        targets=len(seen),
        hits=hits,
        prompts=sum(map(len, by_task.values())),
    )


def check_scores(records, ref, col):
    actual = score(records, col)
    for key, val in actual.items():
        assert isclose(val, float(ref[key]), abs_tol=0.000001), (
            col,
            key,
            val,
            ref[key],
        )


def paper():
    data = rows(ROOT / "ranks.csv")
    for r in rows(ROOT / "recall.csv"):
        if r["lens"] != "Prefix Lens":
            continue
        records = [
            v for v in data if v["model"] == r["model"] and v["layers"] == r["layers"]
        ]
        check_scores(records, r, "rank_1000")
        for b in BUDGETS:
            s = score(records, f"rank_{b}")
            print(f"{r['model']} {r['layers']} layers, {b} draws: {s['macro']:.2f}%")


def controls(folder):
    pairs = defaultdict(list)
    for r in rows(folder / "control_ranks.csv"):
        key = r["group"], r["task"], r["arm"], r["kind"]
        pairs[key].append(r)
    for row in rows(folder / "controls.csv"):
        key = row["split"], row["task"], row["arm"], row["kind"]
        records = pairs.pop(key)
        assert len(records) == int(row["total"])
        assert sum(int(r["target_rank"]) <= 10 for r in records) == int(row["hit"])
        # A missing competitor cannot be counted as a win. Keep the single-sided
        # record in Recall@10, then use the smaller denominator for comparisons.
        dual = [r for r in records if r["foil_rank"]]
        assert len(dual) == int(row["both_scorable"])
        wins, strict = [], []
        for r in dual:
            a, b = int(r["target_rank"]), int(r["foil_rank"])
            wins.append(a <= 10 and a <= b)
            strict.append(a <= 10 and a < b)
            assert int(r["win10"]) == wins[-1]
        assert sum(wins) == int(row["win10"])
        assert sum(strict) == int(row["strict_win10"])
        assert sum(wins) - sum(strict) == int(row["tie10"])
        if row["pairs"]:
            assert len(dual) == 2 * int(row["pairs"])
            for a, b in zip(dual[::2], dual[1::2], strict=True):
                assert (a["target"], a["foil"]) == (b["foil"], b["target"])
                if row["split"] == "same_test":
                    assert a["answer"] == b["answer"]
            for flags, name in (
                (wins, "switched_in10"),
                (strict, "strict_switched_in10"),
            ):
                assert sum(
                    a and b for a, b in zip(flags[::2], flags[1::2], strict=True)
                ) == int(row[name])
    assert not pairs


def head_readers(model):
    folder = ROOT / "archive" / "tri-lens-v1" / model
    data = rows(folder / "target_ranks.csv")
    for r in rows(folder / "general.csv"):
        assert 0 < int(r["projections"]) <= 100
        column = r["reader"] + "-" + r["projections"]
        rule = {"full": None, "absent": "no_visible_id", "unseen": "also_unseen"}[
            r["subset"]
        ]
        subset = [t for t in data if rule is None or t[rule] == "True"]
        check_scores(subset, r, column)
    controls(folder)
    print(model, "head readers and control counts verified")


def earlier_arithmetic():
    """Reconcile the older arithmetic ranks with the later tie-inclusive rule."""
    folder = ROOT / "archive" / "arith-route-v1"
    grouped = defaultdict(list)
    for r in rows(folder / "per-prompt.csv"):
        if r["split"] == "official":
            grouped[r["method"], r["lists"]].append(r)
    for row in rows(folder / "wins-at-10.csv"):
        records = grouped.pop((row["method"], row["lists"]))
        assert len(records) == len({r["index"] for r in records}) == int(row["n"]) == 55
        hits = [
            (int(r["number_rank"]), int(r["foil_rank"]))
            for r in records
            if int(r["number_rank"]) <= 10
        ]
        assert len(hits) == int(row["target_top10"])
        assert sum(a <= b for a, b in hits) == int(row["win10"])
        assert sum(a < b for a, b in hits) == int(row["strict_win10"])
        assert sum(a == b for a, b in hits) == int(row["tie10"])
    assert not grouped
    print("earlier arithmetic recount verified")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so validation assertions are enabled.")
    paper()
    earlier_arithmetic()
    for model in ("olmo", "qwen"):
        head_readers(model)
