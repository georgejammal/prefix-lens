"""Compare the constrained country decoder on identical trials and on locked cities."""

from analysis import OUT, S, read, save_csv, pct, boot
from country_gate import retell
from collections import defaultdict


def table(folder):
    path = folder / "delegations"
    if not (path / "metrics.json").exists():
        return [], [], []
    targets = {
        r["id"]: r
        for r in read(S / "delegations.json") + read(S / "held.json")
        if r["split"] != "train"
    }
    summary = []
    cases = []
    comparison = []
    bank = {}
    for method in ("J++", "Prefix", "final", "city-centered"):
        file = path / (method + ".json")
        if not file.is_file():
            continue
        rows = read(file)
        assert len(rows) in (792, 1168)
        for distinct in [False, True]:
            index = defaultdict(list)
            for p in rows:
                y = retell(p, distinct)
                # Only compare with the annotation after both nouns and the verb are fixed.
                r = targets[p["id"]]
                correct = [w.lower() for w in r["roles"]]
                exact = int(y == correct)
                complete = int(None not in y)
                a, b, c = [int(x == w) for x, w in zip(y, correct)]
                item = dict(
                    split=r["split"],
                    group=r["group"],
                    pair=r["pair"],
                    item=r["id"],
                    method=method,
                    distinct=distinct,
                    gold=r["target"],
                    prompt=r["prompt"],
                    complete=complete,
                    hit=exact,
                    agent=a,
                    verb=b,
                    patient=c,
                    word_order_error=int(y == correct[::-1]),
                    decoded="{} will {} {}.".format(
                        (y[0] or "[missing]").title(),
                        y[1],
                        (y[2] or "[missing]").title(),
                    ),
                )
                index[r["split"]].append(item)
                cases.append(item)
            for part, data in index.items():
                key = method, part, distinct
                bank[key] = data
                pairs = defaultdict(list)
                for r in data:
                    pairs[r["pair"]].append(r["hit"])
                assert all(len(v) == 2 for v in pairs.values())
                hit = [r["hit"] for r in data]
                n = len(data)
                group = [r["group"] for r in data]
                lo, hi = boot(hit, group)
                summary.append(
                    dict(
                        split=part,
                        method=method,
                        distinct=distinct,
                        n=n,
                        complete=sum(x["complete"] for x in data),
                        correct=sum(hit),
                        exact_pct=pct(hit),
                        low=lo,
                        high=hi,
                        pairs=len(pairs),
                        both=sum(all(x) for x in pairs.values()),
                        groups=len(set(group)),
                        agent=sum(r["agent"] for r in data),
                        verb=sum(r["verb"] for r in data),
                        patient=sum(r["patient"] for r in data),
                        reversed=sum(r["word_order_error"] for r in data),
                    )
                )
    for (method, part, distinct), a in bank.items():
        if method != "Prefix":
            continue
        b = bank["J++", part, distinct]
        assert [r["item"] for r in a] == [r["item"] for r in b]
        diff = [x["hit"] - y["hit"] for x, y in zip(a, b)]
        left, right = boot(diff, [r["group"] for r in a])
        comparison.append(
            dict(
                split=part,
                distinct=distinct,
                n=len(diff),
                prefix_only=diff.count(1),
                jpp_only=diff.count(-1),
                delta=pct(diff),
                low=left,
                high=right,
            )
        )
    return summary, comparison, cases


if __name__ == "__main__":
    data = defaultdict(list)
    for tag, suffix in [("native", ""), ("volta", "-volta")]:
        for m in ("olmo", "qwen", "gemma"):
            out = table(OUT / ("implicit-v1" + suffix) / m)
            for key, rows in zip(
                ("countries", "country_gaps", "country_sentences"), out
            ):
                data[key].extend(dict(backend=tag, model=m, **x) for x in rows)
    for f, v in data.items():
        save_csv(f, v)
    print({k: len(v) for k, v in data.items()})
