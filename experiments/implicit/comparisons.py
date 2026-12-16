"""Paired controls from saved records only. No inference or refitting."""

from analysis import OUT, S, HERE, get, read, save_csv, pct, boot
from collections import defaultdict
from statistics import mean
import numpy as np
from roles import report


def matched(root, m, n, rows, part):
    heads = (
        read(root / "heads.json")[:n]
        if m == "gemma"
        else read(HERE / "frozen" / "benchmark" / m / "heads.json")
    )
    first = {}
    for i, (layer, head) in enumerate(heads):
        first.setdefault(layer, i)
    assert len(heads) == n
    stats = []
    for limit in [5, (n + 1) // 4, (n + 1) // 2, 3 * (n + 1) // 4, n + 1]:
        idx = [j for j in sorted(first) if j < limit]
        if not idx:
            continue
        vals = defaultdict(list)
        for r in rows:
            if not r.get("methods"):
                continue
            a, b = (np.asarray(r["methods"][k]) for k in ("J++", "Prefix"))
            assert a.shape == b.shape and a.shape[1] == n
            c = r["case"]
            nums = [
                float((x.min(1) <= 10).mean())
                for x in (a[:, idx], b[:, [first[j] for j in idx]])
            ]
            vals[c["task"]].append([c.get("group", c.get("item")), *nums])
        for name, data in vals.items():
            group, a, b = zip(*data)
            gain = np.subtract(b, a)
            lo, hi = boot(gain, group)
            stats.append(
                dict(
                    split=part,
                    task=name,
                    through=limit,
                    lists=len(idx),
                    n=len(data),
                    jpp=pct(a),
                    prefix=pct(b),
                    gap=pct(gain),
                    low=lo,
                    high=hi,
                    blocks=" ".join(map(str, idx)),
                )
            )
        if part == "test":
            now = [z for z in stats if z["through"] == limit]
            stats.append(
                dict(
                    split=part,
                    task="macro",
                    through=limit,
                    lists=len(idx),
                    n=len(rows),
                    jpp=round(mean(v["jpp"] for v in now), 3),
                    prefix=round(mean(v["prefix"] for v in now), 3),
                    gap=round(mean(v["gap"] for v in now), 3),
                    blocks=" ".join(map(str, idx)),
                )
            )
    return stats


def delegation_table(folder):
    dst = folder / "delegations"
    if not (dst / "metrics.json").exists():
        return [], []
    raw = [
        dict(r, roles=[w.lower() for w in r["roles"]])
        for r in read(S / "delegations.json")
        if r["split"] != "train"
    ]
    out = []
    preds = []
    for key, z in read(dst / "metrics.json").items():
        pred = read(dst / (key + ".json"))
        if len(pred) > len(raw):
            raw.extend(
                dict(r, roles=[w.lower() for w in r["roles"]])
                for r in read(S / "held.json")
            )
        correct = report(pred, raw)
        for split, stats in z.items():
            assert all(stats[t] == u for t, u in correct[split].items())
            vals = []
            groups = []
            for p, r in zip(pred, raw, strict=True):
                assert p["id"] == r["id"]
                if r["split"] != split:
                    continue
                gold = r["roles"]
                guess = p["words"]
                ok = gold == guess
                hit = (
                    gold[0] in p["subject10"]
                    and gold[2] in p["object10"]
                    and gold[1] == guess[1]
                )
                groups.append(r["group"])
                vals.append([int(ok), int(hit)])
                preds.append(
                    dict(
                        item=r["id"],
                        split=split,
                        arm=key,
                        prompt=r["prompt"],
                        gold=r["target"],
                        predicted=f"{guess[0].title()} will {guess[1]} {guess[2].title()}.",
                        correct=int(ok),
                        top10=int(hit),
                    )
                )
            a, b = zip(*vals)
            assert (
                len(vals) == (112 if split == "held_countries" else 264)
                and sum(a) == stats["sentence"]
                and sum(b) == stats["top10"]
            )
            lo, hi = boot(a, groups)
            out.append(
                dict(
                    arm=key,
                    split=split,
                    **stats,
                    exact_pct=pct(a),
                    top10_pct=pct(b),
                    low=lo,
                    high=hi,
                )
            )
    return out, preds


def common(cohorts, part):
    # Same input text and same named concept in every model. A label that is not
    # scoreable in one tokenizer is left out in every model here.
    if len(cohorts) != 3:
        return []
    groups = {}

    def index(rows):
        data = {}
        for r in rows:
            if not r.get("methods"):
                continue
            x = r["case"]
            task = x["task"]
            name = x.get("name", x.get("item"))
            labels = r["keep"] if "keep" in r else r["labels"]
            groups[task, name] = x.get("group", name)
            for i, label in enumerate(labels):
                key = task, name, label
                assert key not in data
                data[key] = [
                    int(min(r["methods"][m][i]) <= 10) for m in ["J++", "Prefix"]
                ]
        return data

    d = {k: index(v) for k, v in cohorts.items()}
    keys = sorted(set.intersection(*(set(t) for t in d.values())))
    out = []
    for m, x in d.items():
        byprompt = defaultdict(list)
        for k in keys:
            byprompt[k[:2]].append(x[k])
        for task in sorted({k[0] for k in keys}):
            items = {k: np.mean(v, 0) for k, v in byprompt.items() if k[0] == task}
            a, b = zip(*items.values())
            lo, hi = boot(np.subtract(b, a), [groups[k] for k in items])
            out.append(
                dict(
                    model=m,
                    split=part,
                    task=task,
                    prompts=len(items),
                    targets=sum(k[0] == task for k in keys),
                    jpp=pct(a),
                    prefix=pct(b),
                    delta=pct(np.subtract(b, a)),
                    low=lo,
                    high=hi,
                )
            )
    return out


def swap_deltas(folder):
    out = []
    for name in ["swap_original", "swap_more"]:
        clean = [r for r in get(folder / name) if "conditions" in r]
        if not clean:
            continue
        units = [r["trial"]["intermediate"] for r in clean]
        for arm, ref in [
            ("source", "shuffle"),
            ("current", "dense"),
            ("source", "dense"),
        ]:
            for s in clean[0]["conditions"][arm]["grid"]:

                def calc(k):
                    return np.array(
                        [
                            int(r["conditions"][k]["grid"][s]["replacement"] == 1)
                            for r in clean
                        ]
                    )

                a, b = map(calc, [arm, ref])
                lo, hi = boot(a - b, units)
                out.append(
                    dict(
                        split=name,
                        arm=arm,
                        control=ref,
                        scale=s,
                        eligible=len(a),
                        score=pct(a),
                        reference=pct(b),
                        delta=pct(a - b),
                        low=lo,
                        high=hi,
                        only_arm=int((a * (1 - b)).sum()),
                        only_control=int(((1 - a) * b).sum()),
                    )
                )
    return out


if __name__ == "__main__":
    results = defaultdict(list)
    for backend, suffix in [("native", ""), ("volta", "-volta")]:
        cohorts = defaultdict(dict)
        for m, n in [("olmo", 31), ("qwen", 63), ("gemma", 59)]:
            folder = OUT / ("implicit-v1" + suffix) / m
            for part in ["test", "extra"]:
                sample = get(folder / part)
                if not sample:
                    continue
                cohorts[part][m] = sample
                results["matched_depth"].extend(
                    dict(model=m, backend=backend, **r)
                    for r in matched(folder, m, n, sample, part)
                )
            for key, rows in zip(
                ["delegations", "delegation_predictions", "swap_deltas"],
                (*delegation_table(folder), swap_deltas(folder)),
                strict=True,
            ):
                results[key].extend(dict(model=m, backend=backend, **v) for v in rows)
        for part in cohorts:
            results["common_cases"].extend(
                dict(backend=backend, **r) for r in common(cohorts[part], part)
            )
    for k, v in results.items():
        save_csv(k, v)
    print({k: len(v) for k, v in results.items()})
