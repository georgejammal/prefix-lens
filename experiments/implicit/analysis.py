"""Rebuild descriptive tables from individually committed trial records. No model required."""

import csv, json
from collections import defaultdict
from statistics import mean
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
S = HERE / "srcdata"
OUT = HERE.parents[1] / "outputs"
REPORT = OUT / "implicit-report"
REPORT.mkdir(parents=True, exist_ok=True)
READERS = ["J++", "Prefix"]


def read(p):
    return json.loads(Path(p).read_text())


def get(folder):
    files = sorted(folder.glob("[0-9]*.json"))
    if not files:
        return []
    # Require a committed summary or the exact protocol count. A live worker
    # can be in the middle of a reciprocal pair while this table is rebuilt.
    if folder.name in {"test", "extra", "official", "same_test", "contrast"}:
        meta = folder.with_suffix(".json")
        if not meta.exists():
            return []
        summary = read(meta)
        required = summary.get("count", summary.get("n"))
    else:
        required = {
            "swap_original": 90,
            "swap_more": 432,
            "double": 432,
            "donor": 216,
            "cross": 174,
            "suppression": 440,
            "roleswap": 144,
        }.get(folder.name, len(files))
    if len(files) != required:
        return []
    assert [int(f.stem) for f in files] == list(range(required))
    return [read(f) for f in files]


def save_csv(name, data):
    if not data:
        return
    path = REPORT / f"{name}.csv"
    with path.open("w", newline="") as fp:
        w = csv.DictWriter(
            fp, fieldnames=list(dict.fromkeys(k for x in data for k in x))
        )
        w.writeheader()
        w.writerows(data)


def boot(diff, groups, seed=2309):
    # Resample conceptual units rather than pretending paraphrases are independent.
    g = defaultdict(list)
    for k, x in zip(groups, diff):
        g[k].append(x)
    if len(g) < 2:
        return None, None
    rng = np.random.default_rng(seed)
    n = np.array(list(map(len, g.values())))
    s = np.array(list(map(sum, g.values())))
    I = rng.integers(0, len(g), (3000, len(g)))
    return [
        round(x * 100, 2)
        for x in np.quantile(s[I].sum(1) / n[I].sum(1), [0.025, 0.975])
    ]


def pct(arr):
    return round(100 * mean(map(float, arr)), 3) if len(arr) else None


def readout(folder, split):
    rows = get(folder / split)
    if not rows:
        return []
    results = []
    for subset in (
        ["all", "correct", "unseen", "correct_unseen"] if split == "extra" else ["all"]
    ):
        tasks = defaultdict(list)
        for r in rows:
            x = r["case"]
            if not r.get("methods"):
                continue
            if "correct" in subset and not r.get("correct", False):
                continue
            keys = r.get("keep", list(x.get("labels", {})))
            ranks = r["methods"]
            assert len(keys) == len(ranks["J++"]) == len(ranks["Prefix"])
            ids = [
                i
                for i, w in enumerate(keys)
                if "unseen" not in subset or w not in r.get("train_seen", [])
            ]
            if not ids:
                continue
            views = [x["task"]]
            if split == "extra" and "family" in x:
                views.append(x["task"] + "-" + x["family"])
            b = [sum(min(ranks[m][i]) <= 10 for i in ids) / len(ids) for m in READERS]
            for t in views:
                tasks[t].append((x.get("group", x.get("item")), len(ids), *b))
        for name, vals in tasks.items():
            groups, ns, a, b = zip(*vals)
            lo, hi = boot(np.subtract(b, a), groups)
            results.append(
                dict(
                    split=split,
                    subset=subset,
                    task=name,
                    n=len(vals),
                    targets=sum(ns),
                    clusters=len(set(groups)),
                    jpp=pct(a),
                    prefix=pct(b),
                    gain_pp=pct(np.subtract(b, a)),
                    low=lo,
                    high=hi,
                )
            )
        if subset == "all" and split == "test":
            results.append(
                dict(
                    split=split,
                    subset=subset,
                    task="Macro" if len(tasks) == 5 else f"Macro-{len(tasks)}",
                    n=len(rows),
                    jpp=round(mean(x["jpp"] for x in results), 3),
                    prefix=round(mean(x["prefix"] for x in results), 3),
                    gain_pp=round(mean(x["gain_pp"] for x in results), 3),
                )
            )
    return results


def arithmetic(folder):
    outputs = []
    for part in ["official", "contrast", "same_test"]:
        allrows = get(folder / part)
        for task in sorted(set(r["case"]["task"] for r in allrows)):
            for subset in ["all", "correct"] if part == "official" else ["all"]:
                rows = [
                    r
                    for r in allrows
                    if r["case"]["task"] == task and (subset == "all" or r["correct"])
                ]
                if not rows:
                    continue
                for y, foil in (
                    [("accepted", "alt"), ("operation", "opfoil")]
                    if part == "official"
                    else [("y", "foil")]
                ):
                    for method in READERS:
                        pairs = []
                        rec = []
                        for r in rows:
                            t = {
                                w: min(v)
                                for w, v in zip(
                                    r["labels"], r["methods"][method], strict=True
                                )
                            }
                            if y not in t:
                                continue
                            rec.append(t[y] <= 10)
                            if foil in t:
                                pairs.append((t[y], t[foil]))
                        wins = [int(x <= 10 and x <= z) for x, z in pairs]
                        strict = [int(x <= 10 and x < z) for x, z in pairs]
                        out = dict(
                            split=part,
                            subset=subset,
                            task=task,
                            label=y,
                            method=method,
                            n=len(rec),
                            hits=sum(rec),
                            recall=pct(rec),
                            comparable=len(wins),
                            wins=sum(wins),
                            strict=sum(strict),
                            ties=sum(wins) - sum(strict),
                            win_pct=pct(wins),
                            strict_pct=pct(strict),
                        )
                        if part != "official" and len(rows) % 2 == 0:
                            assert all(
                                a["case"]["gold"] == b["case"]["foil"]
                                for a, b in zip(rows[::2], rows[1::2])
                            )
                            out.update(
                                pairs=len(wins) // 2,
                                both=sum(a * b for a, b in zip(wins[::2], wins[1::2])),
                                strict_both=sum(
                                    a * b for a, b in zip(strict[::2], strict[1::2])
                                ),
                            )
                        outputs.append(out)
    return outputs


def swapped(folder, part):
    rows = get(folder / part)
    out = []
    if not rows:
        return out, []
    clean = [r for r in rows if "conditions" in r]
    examples = []
    for row in clean:
        for arm, test in row["conditions"].items():
            for scale, r in test["grid"].items():
                examples.append(
                    dict(
                        item=row["trial"]["name"],
                        split=part,
                        arm=arm,
                        strength=float(scale),
                        source=row["trial"]["intermediate"],
                        swap=row["trial"]["swap_to"],
                        answer=row["trial"]["answer"],
                        replacement=row["trial"]["swap_answer"],
                        sites=test["sites"],
                        hit=min(row["prefix"]) <= 10,
                        clean_old=row["clean"]["original"],
                        clean_new=row["clean"]["replacement"],
                        sham_old=test["sham"]["original"],
                        sham_new=test["sham"]["replacement"],
                        final_old=r["original"],
                        final_new=r["replacement"],
                        delta_logodds=r["logodds"] - test["sham"]["logodds"],
                    )
                )
    for subset in ["eligible", "both_clean", "prefix_hit", "common_hit", "sham_stable"]:
        # Never condition on successful editing. The main denominator is all clean eligible prompts.
        sample = [
            r
            for r in clean
            if (
                subset == "eligible"
                or (
                    subset == "both_clean"
                    and r["trial"].get("peer") in {v["trial"]["name"] for v in clean}
                )
                or (subset == "prefix_hit" and min(r["prefix"]) <= 10)
                or (
                    subset == "common_hit"
                    and max(min(r["prefix"]), min(r["jpp"])) <= 10
                )
                or (
                    subset == "sham_stable"
                    and all(
                        v["sham"]["original"] == 1 for v in r["conditions"].values()
                    )
                )
            )
        ]
        if not sample:
            continue
        for arm in sample[0]["conditions"]:
            for scale in sample[0]["conditions"][arm]["grid"]:
                trials = [r["conditions"][arm] for r in sample]
                hit = [t["grid"][scale]["replacement"] == 1 for t in trials]
                h5 = [
                    t["grid"][scale]["replacement"] <= 5
                    for t, r in zip(trials, sample)
                    if r["clean"]["replacement"] > 5
                ]
                shams = [t["sham"]["replacement"] == 1 for t in trials]
                pairs = {row["trial"]["name"]: v for row, v in zip(sample, hit)}
                together = [
                    v and pairs[r["trial"]["peer"]]
                    for r, v in zip(sample, hit)
                    if r["trial"].get("peer") in pairs
                    and r["trial"]["name"] < r["trial"]["peer"]
                ]
                out.append(
                    dict(
                        split=part,
                        scanned=len(rows),
                        subset=subset,
                        arm=arm,
                        strength=float(scale),
                        eligible=len(sample),
                        unique_sources=len(
                            set(r["trial"]["intermediate"] for r in sample)
                        ),
                        edited=sum(t["sites"] > 0 for t in trials),
                        sites=round(mean(t["sites"] for t in trials), 2),
                        hits=sum(hit),
                        top1=pct(hit),
                        n5=len(h5),
                        hits5=sum(h5),
                        top5=pct(h5),
                        sham_hits=sum(shams),
                        sham_correct=sum(t["sham"]["original"] == 1 for t in trials),
                        reciprocal_pairs=len(together),
                        both=sum(together),
                    )
                )
    return out, examples


def suppression(folder, model):
    rows = [r for r in get(folder / "suppression") if "skip" not in r]
    if not rows:
        return []
    n = len(rows[0]["conditions"]["focus"]["clean"]["Prefix"][0])
    order = (
        read(folder / "heads.json")[:n]
        if model == "gemma"
        else read(HERE / "frozen" / "benchmark" / model / "heads.json")
    )
    # Use physical depth, not the calibration rank of a head.
    depth = {"J++": np.arange(n), "Prefix": np.array([v[0] for v in order])}
    results = []
    for subset in ["all", "no_visible_member"]:
        cases = [r for r in rows if subset == "all" or not r["visible"]]
        for name in READERS:
            d = depth[name] / (n + 1)
            # All ranks in band, plus single-list average to avoid unequal opportunities by band.
            bands = {
                "all": (d >= 0),
                "early": d < 0.5,
                "middle": (d >= 0.5) & (d < 0.75),
                "late": d >= 0.75,
                "post": d >= 0.5,
            }
            for mode in ["clean", "ablate", "null"]:
                for cond in (
                    ["focus", "suppress", "mention", "none"]
                    if mode == "clean"
                    else ["focus", "suppress"]
                ):
                    metrics = defaultdict(list)
                    for r in cases:
                        X = np.asarray(r["conditions"][cond][mode][name])
                        Y = np.asarray(r["conditions"][cond]["clean"][name])
                        assert X.shape == Y.shape == (len(r["copied"]), n)
                        for band, idx in bands.items():
                            if idx.any():
                                hits = X[:, idx] <= 10
                                metrics[band].append(
                                    (
                                        hits.any(1).mean(),
                                        hits.mean(),
                                        hits.any(),
                                        (Y[:, idx] <= 10).any(1).mean(),
                                        float((1.0 / X[:, idx].min(1)).mean()),
                                    )
                                )
                    for band, vals in metrics.items():
                        hit, slot, anypos, clean, rr = zip(*vals)
                        results.append(
                            dict(
                                subset=subset,
                                method=name,
                                band=band,
                                lists=int(bands[band].sum()),
                                condition=cond,
                                intervention=mode,
                                n=len(vals),
                                mean_copy_hit=pct(hit),
                                mean_slot_hit=pct(slot),
                                per_prompt_any=pct(anypos),
                                delta_pp=pct(np.subtract(hit, clean)),
                                mean_rr=round(mean(rr), 6),
                            )
                        )
    return results


def sentence(folder):
    f = folder / "sentence" / "metrics.json"
    if not f.exists():
        return []
    r = read(f)
    result = []
    for arm, stats in r.items():
        for split, v in stats.items():
            result.append(dict(arm=arm, split=split, **v))
    y = read(folder / "sentence" / "frozen.json")
    truth = {x["id"]: x for x in read(S / "sentences.json")}
    for name in READERS:
        for split in ["new_pairs", "new_wording"]:
            cases = [
                row
                for row in y
                if not row["unscoreable"] and truth[row["id"]]["split"] == split
            ]
            result.append(
                dict(
                    arm="frozen-" + name,
                    split=split,
                    n=len(cases),
                    any_hit=sum(min(t[name]) <= 10 for t in cases),
                    all_words=sum(max(t[name]) <= 10 for t in cases),
                )
            )
    return result


def main():
    data = defaultdict(list)
    for suffix, backend in [("", "native"), ("-volta", "volta")]:
        for model in ["olmo", "qwen", "gemma"]:
            folder = OUT / ("implicit-v1" + suffix) / model
            if not folder.exists():
                continue

            def put(k, rows):
                data[k].extend(dict(backend=backend, model=model, **r) for r in rows)

            for part in ["test", "extra"]:
                put("readouts", readout(folder, part))
            poetry = folder / "poetry_unfiltered.json"
            if poetry.exists():
                rows = read(poetry)
                stats = {
                    k: pct([mean(min(t) <= 10 for t in z["methods"][k]) for z in rows])
                    for k in READERS
                }
                put(
                    "readouts",
                    [
                        dict(
                            split="separate",
                            subset="unfiltered",
                            task="poetry",
                            n=len(rows),
                            jpp=stats["J++"],
                            prefix=stats["Prefix"],
                            gain_pp=round(stats["Prefix"] - stats["J++"], 3),
                        )
                    ],
                )
            put("arithmetic", arithmetic(folder))
            for part in ["swap_original", "swap_more"]:
                a, b = swapped(folder, part)
                put("swaps", a)
                put("swap_trials", b)
            put("suppression", suppression(folder, model))
            put("sentences", sentence(folder))
    for k, v in data.items():
        save_csv(k, v)
    print({k: len(v) for k, v in data.items()})


if __name__ == "__main__":
    main()
