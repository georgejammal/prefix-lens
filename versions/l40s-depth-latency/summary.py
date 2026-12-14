"""Summarize matched latencies, excluding prefill and warmup."""

from pathlib import Path
import json
import csv
import statistics as stats
import sys
from collections import Counter

HERE = Path(__file__).resolve().parent
FOLDER = HERE.parents[1] / "outputs" / HERE.name


def summarize(model):
    n = {"qwen": 63, "olmo": 31}[model]
    depths = [(n + 1) * i // 8 for i in range(1, 8)]
    data = json.loads((FOLDER / f"{model}.json").read_text())
    inputs = json.loads((HERE / f"{model}.json").read_text())
    cases = {row["index"]: row for row in inputs}
    raw = data["rows"]
    assert data["model"] == model and len(data["gpus"]) == (2 if n == 63 else 1)
    assert all("L40S" in item for item in data["gpus"])
    assert len(raw) == 30 and {(r["index"], r["repeat"]) for r in raw} == {
        (i, k) for i in cases for k in range(3)
    }
    assert set(Counter(x["task"] for x in raw).values()) == {6}
    names = ["normal", "jpp7", f"jpp{n}", "prefix1000"]
    for r in raw:
        assert r["length"] == len(cases[r["index"]]["ids"])
        a = r["trials"]
        assert len({v["token"] for v in a.values()}) == 1
        assert [a[m]["lists"] for m in names] == [0, 7, n, 1000]
        assert a["jpp7"]["layers"] == depths and a[f"jpp{n}"]["layers"] == list(
            range(n)
        )
    for i in cases:
        for k in names:
            repeat = [r["trials"][k] for r in raw if r["index"] == i]
            assert len({x["token"] for x in repeat}) == 1
            if k != "normal" and len({x["top_hash"] for x in repeat}) != 1:
                print("Warning, top-10 ID differences across repeats", model, i, k)
    ts = {m: [r["trials"][m]["ms"] for r in raw] for m in names}
    rows = []
    for m in names:
        t = ts[m]
        diff = [x - y for x, y in zip(t, ts["normal"])]
        rows.append(
            dict(
                model=model,
                job=data["job"],
                host=data["host"],
                gpus=len(data["gpus"]),
                mode=m,
                steps=len(t),
                mean_ms=stats.mean(t),
                median_ms=stats.median(t),
                mean_added_ms=stats.mean(diff),
                median_added_ms=stats.median(diff),
                added_pct=100 * stats.mean(diff) / stats.mean(ts["normal"]),
                mean_vs_jpp7_ms=stats.mean(t) - stats.mean(ts["jpp7"]),
            )
        )
    return rows


if __name__ == "__main__":
    result = []
    for model in ("qwen", "olmo"):
        if (FOLDER / f"{model}.json").exists():
            result.extend(summarize(model))
    if not result:
        sys.exit("No completed timing records yet.")
    with (FOLDER / "latency.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(result[0]))
        w.writeheader()
        w.writerows(result)
    print((FOLDER / "latency.csv").read_text())
