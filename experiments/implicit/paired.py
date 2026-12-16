"""Direct head swaps, order-sensitive behavior, and instruction contrasts."""

from analysis import OUT, READERS, HERE, read, get, save_csv, pct, boot
import numpy as np


def donors(folder):
    trials = [v for r in get(folder / "donor") for v in r.get("edits", [])]
    if not trials:
        return []
    index = {r["name"]: r for r in trials}
    assert len(trials) == len(index) and all(
        index[r["peer"]]["peer"] == r["name"] for r in trials
    )
    out = []
    for name in trials[0]["edits"]:
        for scale in ["1.0", "2.0"]:
            hit = lambda r: int(r["edits"][name][scale]["replacement"] == 1)
            replies = [r["edits"][name][scale] for r in trials]
            logodds = np.array(
                [q["logodds"] - r["sham"]["logodds"] for q, r in zip(replies, trials)]
            )
            out.append(
                dict(
                    selection=name,
                    scale=scale,
                    n=len(trials),
                    sham_ok=sum(r["sham"]["original"] == 1 for r in trials),
                    flips=sum(map(hit, trials)),
                    top1=pct(list(map(hit, trials))),
                    both=sum(
                        hit(r) * hit(index[r["peer"]])
                        for r in trials
                        if r["name"] < r["peer"]
                    ),
                    pairs=len(trials) // 2,
                    mean_delta=round(logodds.mean(), 4),
                    median_delta=round(np.median(logodds), 4),
                )
            )
    return out


def paired_suppression(folder, model):
    cases = [r for r in get(folder / "suppression") if "skip" not in r]
    if not cases:
        return []
    n = len(cases[0]["conditions"]["focus"]["clean"]["Prefix"][0])
    order = (
        read(folder / "heads.json")[:n]
        if model == "gemma"
        else read(HERE / "frozen" / "benchmark" / model / "heads.json")
    )
    out = []
    for method in READERS:
        I = np.arange(n) if method == "J++" else np.array([j for j, h in order])
        early = I < 0.5 * (n + 1)
        later = ~early
        if not early.any() or not later.any():
            continue
        for condition in ("focus", "suppress", "mention", "none"):
            p = []
            for r in cases:
                v = r["conditions"][condition]
                X = np.asarray(v["clean"][method])
                # For each copied token, did retrieval appear early but vanish later?
                early_hit = (X[:, early] <= 10).any(1)
                late_hit = (X[:, later] <= 10).any(1)
                base = early_hit & ~late_hit
                obs = dict(
                    early_hit=early_hit.mean(),
                    late_hit=late_hit.mean(),
                    dropout=base.mean(),
                    any_dropout=base.any(),
                    ever_early=early_hit.any(),
                    ever_late=late_hit.any(),
                )
                if "ablate" in v:
                    tr = (
                        (np.asarray(v["ablate"][method])[:, later] <= 10)
                        .any(1)
                        .astype(float)
                    )
                    null = (
                        (np.asarray(v["null"][method])[:, later] <= 10)
                        .any(1)
                        .astype(float)
                    )
                    obs.update(
                        ablate=tr.mean(), null=null.mean(), diff=(tr - null).mean()
                    )
                p.append(obs)
            rec = dict(
                method=method,
                condition=condition,
                n=len(p),
                early_slots=int(early.sum()),
                late_slots=int(later.sum()),
            )
            for key in p[0]:
                rec[key] = pct([x[key] for x in p])
            if "diff" in p[0]:
                lo, hi = boot(
                    [x["diff"] for x in p], [r["topic"]["name"] for r in cases]
                )
                rec.update(diff_low=lo, diff_high=hi)
            out.append(rec)
        # In this direct contrast both conditions name the same topic.
        for part, idx in [
            ("early", early),
            ("late", later),
            ("all", np.ones_like(early)),
        ]:
            vals = []
            for r in cases:
                a, b = [
                    np.asarray(r["conditions"][c]["clean"][method])[:, idx].min(1)
                    for c in ["focus", "suppress"]
                ]
                vals.append(
                    (
                        (a < b).mean(),
                        (a == b).mean(),
                        (a > b).mean(),
                        ((a <= 10).astype(float) - (b <= 10)).mean(),
                    )
                )
            better, tie, worse, diff = zip(*vals)
            lo, hi = boot(diff, [r["topic"]["name"] for r in cases])
            out.append(
                dict(
                    method=method,
                    condition="focus_vs_suppress_" + part,
                    n=len(cases),
                    better=pct(better),
                    tie=pct(tie),
                    worse=pct(worse),
                    delta_pp=pct(diff),
                    delta_low=lo,
                    delta_high=hi,
                )
            )
    return out


def main():
    d = []
    s = []
    for b, label in [("", "native"), ("-volta", "volta")]:
        for m in ["olmo", "qwen", "gemma"]:
            folder = OUT / ("implicit-v1" + b) / m
            if not folder.exists():
                continue
            d.extend(dict(backend=label, model=m, **r) for r in donors(folder))
            s.extend(
                dict(backend=label, model=m, **r) for r in paired_suppression(folder, m)
            )
    save_csv("donor", d)
    save_csv("instruction_effects", s)
    print("Paired", len(d), len(s))


if __name__ == "__main__":
    main()
