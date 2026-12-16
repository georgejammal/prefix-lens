"""Post hoc, target-independent tiebreaking on already computed lists.

Apply the same rule to any vocabulary entry. The saved ranks are the best
accepted variants for each concept in each list. No fitted weights or extra
vocabulary projections. Winning rank and number of hits are not interchangeable.
"""

from analysis import OUT, get, save_csv, READERS
from fractions import Fraction


def keys(ranks):
    top = min(ranks)
    support = sum(Fraction(1, r) for r in ranks if r <= 10)
    return {
        "ties": (-top,),
        "strict": (-top,),
        "break_ties": (-top, support),
        "support": (support,),
    }


def metrics(data, domain):
    table = []
    for m in READERS:
        rows = []
        for r in data:
            if not r.get("methods"):
                rows.append(None)
                continue
            if domain == "cities":
                y, f = r["methods"][m]
            else:
                rank = dict(zip(r["labels"], r["methods"][m], strict=True))
                if domain == "official":
                    if "alt" not in rank:
                        continue
                    y, f = rank["accepted"], rank["alt"]
                else:
                    y, f = rank["y"], rank["foil"]
            if min(y) > 10:
                rows.append({k: False for k in keys(y)})
                continue
            u, v = keys(y), keys(f)
            rows.append({k: u[k] >= v[k] if k == "ties" else u[k] > v[k] for k in u})
        if not rows:
            continue
        single = domain == "official"
        groups = (
            [[r] for r in rows]
            if single
            else [
                [x, y]
                for x, y in zip(rows[::2], rows[1::2], strict=True)
                if x is not None and y is not None
            ]
        )
        for k in ["ties", "strict", "break_ties", "support"]:
            table.append(
                dict(
                    task=domain,
                    method=m,
                    rule=k,
                    unit="item" if single else "pair",
                    n=len(groups),
                    wins=sum(all(x[k] for x in g) for g in groups),
                )
            )
    return table


if __name__ == "__main__":
    out = []
    for backend, tag in [("native", ""), ("volta", "-volta")]:
        for model in ["olmo", "qwen", "gemma"]:
            root = OUT / ("implicit-v1" + tag) / model
            for part, name in [
                ("double", "cities"),
                ("official", "official"),
                ("contrast", "other_value"),
                ("same_test", "same_value"),
            ]:
                rr = get(root / part)
                if part == "same_test":
                    rr = [r for r in rr if r["case"]["task"] == "arithmetic"]
                out.extend(
                    dict(backend=backend, model=model, **r) for r in metrics(rr, name)
                )
    save_csv("rank_support", out)
    print(len(out), "support tests")
