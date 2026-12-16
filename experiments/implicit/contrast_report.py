"""Analyze strict switching on both members of a city pair, with ties broken out."""

import numpy as np
from analysis import get, read, OUT, S, save_csv, READERS


def double(folder):
    src = get(folder / "double")
    if len(src) != 432:
        return []
    pairs = []
    for a, b in zip(src[::2], src[1::2], strict=True):
        x, y = a["case"], b["case"]
        assert (
            x["pair"] == y["pair"]
            and x["target"] == y["foil"]
            and x["foil"] == y["target"]
        )
        assert x["prompt"].rsplit("first", 1)[0] == y["prompt"].rsplit("second", 1)[0]
        if "methods" in a and "methods" in b:
            pairs.append([a, b])
    results = []
    for part in ["all", "both_correct", "language", "capital", "state"]:
        cohort = [
            p
            for p in pairs
            if part == "all"
            or (part == "both_correct" and p[0]["correct"] and p[1]["correct"])
            or p[0]["case"]["type"] == part
        ]
        if not cohort:
            continue
        for method in READERS:
            z = np.asarray(
                [[list(map(min, t["methods"][method])) for t in p] for p in cohort]
            )
            y, f = z[..., 0], z[..., 1]
            hit = y <= 10
            strict = hit & (y < f)
            tied = hit & (y <= f)
            results.append(
                dict(
                    subset=part,
                    method=method,
                    pairs=len(cohort),
                    readout_hits=int(hit.sum()),
                    recall=float(hit.mean() * 100),
                    target_strict=int(strict.sum()),
                    equal=int((hit & (y == f)).sum()),
                    both_strict=int(strict.all(1).sum()),
                    both_with_ties=int(tied.all(1).sum()),
                    both_top10=int((hit & (f <= 10)).sum()),
                    strict_pct=round(100 * strict.all(1).mean(), 2),
                    with_ties_pct=round(100 * tied.all(1).mean(), 2),
                )
            )
    return results


def factor(folder):
    f = folder / "factor" / "metrics.json"
    if not f.exists():
        return []
    d = read(f)
    out = []
    for method, stats in d.items():
        preds = read(f.parent / (method + ".json"))
        truth = {
            v["id"]: v
            for name in ["sentences", "transfer"]
            for v in read(S / (name + ".json"))
            if v["split"] != "train"
        }
        assert set(t["id"] for t in preds) == set(truth)
        for split, vals in stats.items():
            test = [p for p in preds if truth[p["id"]]["split"] == split]
            assert len(test) == vals["n"] == 360
            assert (
                sum(p["words"] == truth[p["id"]]["roles"] for p in test)
                == vals["sentence"]
            )
            ok = [int(p["words"] == truth[p["id"]]["roles"]) for p in test]
            assert sum(x * y for x, y in zip(ok[::2], ok[1::2])) == vals["both"]
            out.append(dict(method=method, split=split, **vals))
    return out


def main():
    sets = []
    fac = []
    for suffix, label in [("", "native"), ("-volta", "volta")]:
        for m in ["olmo", "qwen", "gemma"]:
            folder = OUT / ("implicit-v1" + suffix) / m
            if not folder.exists():
                continue
            sets.extend(dict(backend=label, model=m, **x) for x in double(folder))
            fac.extend(dict(backend=label, model=m, **x) for x in factor(folder))
    save_csv("distractors", sets)
    save_csv("factor", fac)
    print("Control tables", len(sets), len(fac))


if __name__ == "__main__":
    main()
