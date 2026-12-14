"""Validate the fixed cohort and tabulate every strength before choosing a per-method maximum."""

import hashlib, json, csv
from pathlib import Path
from collections import defaultdict

base = Path(__file__).resolve().parents[2] / "outputs"
folder = base / "kv-baselines-v1"
grid = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0)
methods = ("Logit", "Tuned", "J", "R", "vanilla", "all", "producer_50")


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


digest = sha(Path(__file__).with_name("evaluate.py").read_bytes())


def summarize():
    groups = defaultdict(list)
    cohort = []
    for path in sorted((base / "kv-edge-swap-v1/qwen").glob("???.json")):
        record = json.loads(path.read_bytes())
        if record["skip"] or record["clean"]["original_rank"] != 1:
            continue
        cohort.append(path.name)
        new = folder / "qwen" / path.name
        if not new.exists():
            continue
        obj = json.loads(new.read_bytes())
        assert obj["digest"] == digest and sha(path.read_bytes()) == obj["frozen"]
        assert obj["index"] == record["index"] and obj["name"] == record["name"]
        assert obj["clean"]["original_rank"] == obj["sham"]["original_rank"] == 1
        prev = json.loads((base / "kv-strength-v1/qwen" / path.name).read_bytes())
        assert obj["sites"] == sorted(
            [[j - 1, p] for j, p in prev["plan"]["edges"][:50]]
        )
        assert len(obj["rows"]) == len(methods) * len(grid)
        assert {(r["method"], r["strength"]) for r in obj["rows"]} == {
            (m, s) for m in methods for s in grid
        }
        for r in obj["rows"]:
            m = r["method"]
            assert r["n_sites"] == (
                len(obj["sites"])
                if m == "producer_50"
                else (63 if m == "all" else 7) * (len(record["tokens"]) - 1)
            )
            groups[m, r["strength"]].append(r)
    assert len(cohort) == 67
    n = len(groups[methods[0], grid[0]])
    print("Validated", n, "of", len(cohort))
    if not n:
        return
    rows = []
    for m in methods:
        for s in grid:
            tests = groups[m, s]
            assert len(tests) == n
            hits = sum(r["swap_rank"] == 1 for r in tests)
            rows.append(
                dict(
                    method=m,
                    strength=s,
                    top1=hits,
                    prompts=n,
                    percent=100 * hits / n,
                    mean_sites=sum(r["n_sites"] for r in tests) / n,
                )
            )

    def write(name, items):
        with (folder / name).open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(items)

    best = [
        max((r for r in rows if r["method"] == m), key=lambda r: r["top1"])
        for m in methods
    ]
    for r in best:
        print(r["method"], r["strength"], r["top1"], round(r["mean_sites"], 1))
    if n == 67:
        write("grid.csv", rows)
        write("best.csv", best)
        old = {
            (r["method"], float(r["strength"])): int(r["top1"])
            for r in csv.DictReader((base / "kv-strength-v1/combined.csv").open())
        }
        diff = [
            (r["method"], r["strength"], r["top1"], old[r["method"], r["strength"]])
            for r in rows
            if (r["method"], r["strength"]) in old
            and r["top1"] != old[r["method"], r["strength"]]
        ]
        print("Previous run differences", diff)


if __name__ == "__main__":
    summarize()
