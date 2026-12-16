"""Sensitivity check for unequal numbers of slots per depth in the instruction experiment."""

import numpy as np
from analysis import OUT, HERE, get, read, save_csv, pct, boot


def check(root, model):
    rows = get(root / "suppression")
    if len(rows) != 440:
        return []
    rows = [r for r in rows if "skip" not in r]
    n = len(rows[0]["conditions"]["focus"]["clean"]["Prefix"][0])
    heads = (
        read(root / "heads.json")[:n]
        if model == "gemma"
        else read(HERE / "frozen" / "benchmark" / model / "heads.json")
    )
    first = {}
    for slot, (j, h) in enumerate(heads):
        first.setdefault(j, slot)
    out = []
    for band in ("early", "late", "all"):
        keep = [
            j
            for j in sorted(first)
            if band == "all" or (band == "early") == (j < (n + 1) / 2)
        ]
        if not keep:
            continue
        for m, sel in [("J++", keep), ("Prefix", [first[j] for j in keep])]:
            a = []
            for r in rows:

                def ranks(c, z="clean"):
                    return np.asarray(r["conditions"][c][z][m])[:, sel].min(1)

                focus, supp, mention, none = [
                    ranks(x) for x in ["focus", "suppress", "mention", "none"]
                ]
                f, s, t, b = [
                    (x <= 10).astype(float) for x in [focus, supp, mention, none]
                ]

                def change(cond):
                    return (ranks(cond, "ablate") <= 10).astype(float) - (
                        ranks(cond, "null") <= 10
                    ).astype(float)

                a.append(
                    dict(
                        focus=f.mean(),
                        suppress=s.mean(),
                        mention=t.mean(),
                        none=b.mean(),
                        gap=(f - s).mean(),
                        focus_better=(focus < supp).mean(),
                        focus_sham_delta=change("focus").mean(),
                        suppress_sham_delta=change("suppress").mean(),
                    )
                )
            rec = dict(method=m, band=band, lists=len(sel), responses=len(a))
            rec.update({key: pct([x[key] for x in a]) for key in a[0]})
            rec["low"], rec["high"] = boot(
                [x["gap"] for x in a], [x["topic"]["name"] for x in rows]
            )
            out.append(rec)
    return out


if __name__ == "__main__":
    summary = []
    for backend, suffix in [("native", ""), ("volta", "-volta")]:
        for m in ["olmo", "qwen", "gemma"]:
            summary.extend(
                dict(model=m, backend=backend, **r)
                for r in check(OUT / ("implicit-v1" + suffix) / m, m)
            )
    save_csv("same_depth", summary)
    print(len(summary), "matched depth results")
