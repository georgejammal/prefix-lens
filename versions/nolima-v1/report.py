"""Read only saved output. Pair trials before comparing methods."""

import csv, json, sys
from pathlib import Path
import statistics as st
import numpy as np

HERE = Path(__file__).resolve().parent
d = HERE.parents[1] / "outputs" / HERE.name
d.mkdir(exist_ok=True, parents=True)
cases = json.loads((HERE / "cases.json").read_text())
rows = []


def write(path, records):
    if not records:
        return
    with (d / path).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)


def scores(model):
    for f in sorted((d / model / "scores").glob("*.json")):
        s = json.loads(f.read_text())
        i = s["index"]
        c = cases[i]
        assert (
            s["model"] == model
            and s["target"] == c["target"]
            and s["decoy"] == c["decoy"]
        )
        T = s["length"]
        n = 63 if model == "qwen" else 31
        assert s["counts"] == dict(
            seven_current=7,
            all_current=n,
            seven_prefix=7 * T,
            all_prefix=n * T,
            prefix_1000=1000,
            prefix_2000=2000,
            prefix_3000=3000,
        )
        a = s["scores"]
        for j in [0, 1]:
            assert a["all_prefix"][j] <= min(a["all_current"][j], a["seven_prefix"][j])
            assert (
                max(a["all_current"][j], a["seven_prefix"][j]) <= a["seven_current"][j]
            )
            assert a["prefix_3000"][j] <= a["prefix_2000"][j] <= a["prefix_1000"][j]
        ext = d / model / "extended" / f.name
        if ext.exists():
            extra = json.loads(ext.read_text())
            assert (
                extra["sign"] == s["sign"]
                and extra["index"] == i
                and extra["model"] == model
            )
            last = a["prefix_3000"]
            for budget in range(10000, 70001, 10000):
                k = f"prefix_{budget}"
                v = extra["scores"][k]
                assert all(1 <= v[j] <= last[j] for j in [0, 1])
                a[k] = last = v
                s["counts"][k] = budget
        p = d / model / "beam" / f.name
        if p.exists():
            b = json.loads(p.read_text())
            assert b["sign"] == s["sign"]
            assert b["length"] == T and b["index"] == i
            for key in ("target", "decoy"):
                v = b[key]
                sites = v["sites"]
                assert 1 <= v["rank"] <= v["single"] <= v["current"]
                assert (
                    len(sites) == len(set(map(tuple, sites))) and 1 <= len(sites) <= 6
                )
                assert v["weights"] == [1 / len(sites)] * len(sites)
                assert all(
                    0 <= t < T and l in range((n + 1) // 8, n, (n + 1) // 8)
                    for t, l in sites
                )
                if len(sites) > 1:
                    assert sum(t == T - 1 for t, l in sites) == 1
            for key in ["current", "single", "rank"]:
                a["guided_" + key] = [b[t][key] for t in ["target", "decoy"]]
                s["counts"]["guided_" + key] = dict(
                    current=7, single=7 * T, rank=b["target"]["candidates"]
                )[key]
        for method, (rank, decoyrank) in a.items():
            rows.append(
                dict(
                    model=model,
                    index=i,
                    task=c["template"],
                    test=c["code"],
                    depth=c["depth"],
                    target=s["target"],
                    decoy=s["decoy"],
                    length=T,
                    answer=s["answer"],
                    response=s["response"],
                    answer_correct=s["correct"],
                    method=method,
                    candidates=s["counts"][method],
                    rank=rank,
                    decoy_rank=decoyrank,
                )
            )


summary = []
bytarget = []
for model in ["olmo", "qwen"]:
    scores(model)
    m = [r for r in rows if r["model"] == model]
    for method in dict.fromkeys(x["method"] for x in m):
        trial = [r for r in m if r["method"] == method]
        for key in ["all", "correct_only"] + sorted(set(r["target"] for r in trial)):
            sub = [
                x
                for x in trial
                if key == "all"
                or (
                    x["answer_correct"] if key == "correct_only" else x["target"] == key
                )
            ]
            if not sub:
                continue
            y = np.asarray([(x["rank"], x["decoy_rank"]) for x in sub])
            result = dict(
                model=model,
                method=method,
                subset=key,
                n=len(sub),
                answers_correct=sum(x["answer_correct"] for x in sub),
                median_readouts=st.median(x["candidates"] for x in sub),
            )
            for k in [1, 5, 10]:
                hits, dec = (y <= k).sum(0)
                result.update(
                    {
                        f"hits{k}": int(hits),
                        f"recall{k}_pct": round(100 * hits / len(y), 2),
                        f"decoy{k}_pct": round(100 * dec / len(y), 2),
                        f"gap{k}_pp": round(100 * (hits - dec) / len(y), 2),
                    }
                )
            if key == "all":
                print(
                    model,
                    method,
                    len(y),
                    "answer",
                    result["answers_correct"],
                    "R@5",
                    result["recall5_pct"],
                    "R@10",
                    result["recall10_pct"],
                    "decoy",
                    result["decoy10_pct"],
                )
            (summary if key in ["all", "correct_only"] else bytarget).append(result)
write("results.csv", summary)
write("by-target.csv", bytarget)
write("prompt-ranks.csv", rows)
