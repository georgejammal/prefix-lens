"""Require that the two native answers differ. Keep cross-task controls separate."""

from analysis import OUT, get, save_csv, pct, boot
from statistics import mean


def cross_table(folder):
    rows = [r for x in get(folder / "cross") for r in x.get("rows", [])]
    out = []
    for part in [
        "no_copy",
        "correct_other",
        "different_city_capital",
        "language",
        "capital",
    ]:
        clean = [
            r for r in rows if not r["answer_in_prompt"] and not r["other_says_answer"]
        ]
        if part == "correct_other":
            clean = [r for r in clean if r["correct_other"]]
        elif part == "different_city_capital":
            clean = [
                r
                for r in clean
                if r["task"] == "language"
                and r["other_answer"]
                and r["city"] != r["other_answer"]
            ]
        elif part in ["language", "capital"]:
            clean = [r for r in clean if r["task"] == part]
        if not clean:
            continue
        for condition in ("same", "other", "unrelated_task"):
            for index in [0, 1]:
                for method in ("frozen", "random", "norm_matched"):
                    results = [r["conditions"][condition] for r in clean]
                    hits = [int(z[method][index]["replacement"] == 1) for z in results]
                    norm = [
                        int(z["norm_matched"][index]["replacement"] == 1)
                        for z in results
                    ]
                    change = [
                        z[method][index]["logodds"] - z["sham"]["logodds"]
                        for z in results
                    ]
                    unique = {r["country"] for r in clean}
                    diff = [a - b for a, b in zip(hits, norm)]
                    lo, hi = boot(diff, [r["country"] for r in clean])
                    out.append(
                        dict(
                            subset=part,
                            condition=condition,
                            scale=1 + index,
                            selection=method,
                            n=len(clean),
                            countries=len(unique),
                            flips=sum(hits),
                            top1=pct(hits),
                            delta_vs_norm=pct(diff),
                            low=lo,
                            high=hi,
                            change=round(mean(change), 3),
                            sham_ok=sum(z["sham"]["original"] == 1 for z in results),
                        )
                    )
    return out


if __name__ == "__main__":
    results = []
    for suffix, label in [("", "native"), ("-volta", "volta")]:
        for m in ("olmo", "qwen", "gemma"):
            folder = OUT / ("implicit-v1" + suffix) / m
            results.extend(
                dict(backend=label, model=m, **v) for v in cross_table(folder)
            )
    save_csv("cross_donor", results)
    print(len(results), "cross-task contrasts")
