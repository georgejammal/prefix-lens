"""Sensitivity to country choice and action paraphrase, with paired scoring."""

from analysis import OUT, REPORT, S, read, boot, pct, save_csv
from collections import Counter, defaultdict
import csv


def contrasts():
    # Reuse exactly the paired decisions from the saved predictions.
    items = defaultdict(dict)
    with (REPORT / "voice_trials.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["selector"] != "filtered" or row["training"] != "mixed":
                continue
            k = (row["model"], row["split"], row["item"], row["group"])
            items[k][row["method"], row["geometry"]] = int(row["hit"])
    stats = defaultdict(list)
    for (m, s, _, g), x in items.items():
        for name, a, b in [
            ("Prefix vs J++", ("Prefix", "standard"), ("J++", "standard")),
            (
                "Prefix vs J++ after subtraction",
                ("Prefix", "orthogonal"),
                ("J++", "orthogonal"),
            ),
            ("Subtract from Prefix", ("Prefix", "orthogonal"), ("Prefix", "standard")),
            ("Subtract from J++", ("J++", "orthogonal"), ("J++", "standard")),
            ("Prefix vs final", ("Prefix", "standard"), ("final", "standard")),
        ]:
            stats[m, s, name].append((x[a], x[b], g))
    summary = []
    for (m, s, name), v in stats.items():
        assert len(v) == 264
        a, b, g = zip(*v)
        gap = [x - y for x, y in zip(a, b)]
        lo, hi = boot(gap, g)
        countries = {w for group in g for w in group.split("-")}
        assert len(countries) == 12
        loo = [
            pct([d for d, group in zip(gap, g) if c not in group.split("-")])
            for c in countries
        ]
        summary.append(
            dict(
                model=m,
                split=s,
                contrast=name,
                n=len(v),
                left=sum(a),
                right=sum(b),
                delta_pp=pct(gap),
                low=lo,
                high=hi,
                only_left=gap.count(1),
                only_right=gap.count(-1),
                omit_one_min=min(loo),
                omit_one_max=max(loo),
            )
        )
    save_csv("voice_deltas", summary)


def verbs():
    confusion = []
    rows = read(S / "voice.json")
    for m in ["olmo", "qwen", "gemma"]:
        d = OUT / "implicit-v1-volta" / m / "voice"
        if not (d / "done.json").exists():
            continue
        for k in ["Prefix", "J++", "final", "text"]:
            v = read(d / (k + ".json"))
            if k != "text":
                v = v["verbs"]
            for fit, preds in v.items():
                c = Counter()
                for r, (reverse, action) in zip(rows, preds, strict=True):
                    c[r["split"], r["roles"][1], action] += 1
                for (s, y, p), n in sorted(c.items()):
                    confusion.append(
                        dict(
                            model=m,
                            method=k,
                            training=fit,
                            split=s,
                            verb=y,
                            predicted=p,
                            n=n,
                        )
                    )
    save_csv("voice_actions", confusion)


if __name__ == "__main__":
    contrasts()
    verbs()
