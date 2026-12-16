"""Secondary checks on single-trial results, lexical baselines and uncertainty."""

import numpy as np
import pandas as pd
from analyse import *


def lexical():
    # Unigrams are unchanged within reversal. Word n-grams can learn clause order, including "first will be".
    from collections import Counter

    data = []
    for case in prompts:
        text = case["event"].lower().replace(".", " .").split()
        data.append(Counter(tuple(text[i : i + 3]) for i in range(len(text) - 2)))
    feats = sorted(set().union(*(x.keys() for x in data[: dev * 8])))
    X = np.array([[r[x] for x in feats] for r in data])
    return ridge(by_pair(X))


def estimate(v):
    v = v.astype(float)
    return dict(**summary(v), sign_flip_p=perm(v))


def calc(kind):
    meta, r, ex = load(kind)
    idx = [meta["heads"].index(z) for z in meta["selected"]]
    city, agent, patient = [diff(z["mass"]) * 100 for z in r]
    j, a, p, dup = [diff(r[0][k]) for k in ["jpp", "avg", "prefix", "duplicate"]]
    inputs = dict(
        attention=city, selected=city[..., idx], question=(agent - patient) / 2
    )
    phi = dict(
        JPP=j, Mean=a, Prefix=p, Duplicate=dup, Mass=city[..., idx], AllMass=city
    )
    Q = np.tile([1.0, -1.0], len(prompts) // 2)
    text = lexical()
    methods = {k: ridge(v).reshape(-1) for k, v in phi.items()}
    methods["Trigram"] = text.reshape(-1)
    methods["Subject"] = (
        np.array([(-1 if v["voice"] == "passive" else 1) for v in prompts]) * Q
    )
    methods["First"] = np.ones(len(Q))
    results = []
    for k, pred in methods.items():
        tr = pred[dev * 8 :].reshape(66, 2, 2, 2)
        y = np.array([1.0, -1.0])
        hit = (tr * y > 0).astype(float)
        for arm, x in [
            ("Accuracy", hit),
            ("Active", hit[:, :, 0]),
            ("Passive", hit[:, :, 1]),
            ("Both flips", hit.all(-1)),
            ("All eight", hit.all((1, 2, 3))),
        ]:
            u = x.reshape(66, -1).mean(1) * 100
            results.append(dict(model=kind, method=k, metric=arm, **summary(u)))
        for reference in ("JPP", "Prefix", "Mean", "Trigram"):
            delta = hit - ((methods[reference][dev * 8 :].reshape(tr.shape) * y) > 0)
            results.append(
                dict(
                    model=kind,
                    method=k,
                    metric="Delta vs " + reference,
                    **estimate(100 * delta.mean((1, 2, 3))),
                )
            )
        # Against test orientations randomly reversed within unordered country pair.
        f = (tr * y > 0).mean((1, 2, 3)) * 100
        g = (tr * y < 0).mean((1, 2, 3)) * 100
        shuffled = ((f + g).mean() + signs @ (f - g) / len(f)) / 2
        results.append(
            dict(
                model=kind,
                method=k,
                metric="Shuffled",
                value=shuffled.mean(),
                lo=np.percentile(shuffled, 2.5),
                hi=np.percentile(shuffled, 97.5),
                sign_flip_p=(1 + (shuffled >= f.mean() - 1e-9).sum())
                / (1 + len(shuffled)),
            )
        )
    df = pd.DataFrame(results)
    df.to_csv(TAB / f"{kind}-secondary.csv", index=False)
    pred = pd.DataFrame(
        [
            {k: r[k] for k in ["id", "phase", "pair", "verb", "order", "voice", "rev"]}
            for r in prompts
        ]
    )
    for name, a in methods.items():
        pred[name] = a
    pred.to_csv(TAB / f"{kind}-predictions.csv", index=False)
    print(
        kind,
        df[df.metric.isin(["Accuracy", "Active", "Passive", "All eight"])]
        .pivot(index="method", columns="metric", values="value")
        .round(2)
        .to_string(),
    )
    rows = []
    for method, mat in {**inputs, "J++": j, "Prefix": p}.items():
        train = effect(mat[:dev]).mean((0, 1))
        test = effect(mat[dev:]).mean((0, 1))
        for selection, da in [
            ("both", train.mean(0)),
            ("active", train[0]),
            ("surface", (train[0] - train[1]) / 2),
        ]:
            pick = np.argmax(np.abs(da))
            orientation = np.sign(da[pick])
            coefs = effect(mat[dev:])[..., pick].mean(1) * orientation
            loc = idx[pick] if method == "selected" else pick
            l, h = (
                meta["selected"][pick]
                if method == "Prefix"
                else [pick, -1]
                if method == "J++"
                else meta["heads"][loc]
            )
            for m, z in [
                ("active", coefs[:, 0]),
                ("passive", coefs[:, 1]),
                ("actor", coefs.mean(1)),
                ("surface", (coefs[:, 0] - coefs[:, 1]) / 2),
            ]:
                rows.append(
                    dict(
                        model=kind,
                        method=method,
                        selection=selection,
                        layer=l,
                        head=h,
                        orientation=int(orientation),
                        metric=m,
                        **estimate(z),
                    )
                )
    pd.DataFrame(rows).to_csv(TAB / f"{kind}-effects.csv", index=False)
    # Per country-pair shifts of frozen readout and direct attention preference.
    pieces = []
    for key, X in {**inputs, "J++": j, "Prefix": p}.items():
        I, sgn = choose(X)
        score = X[dev:, ..., I].flatten() * sgn
        pieces.append(
            pd.DataFrame(
                dict(
                    model=kind,
                    method=key,
                    event=[t["id"] for t in prompts[dev * 8 :]],
                    score_first_minus_second=score,
                    orientation=sgn,
                    slot=I,
                )
            )
        )
    pd.concat(pieces).to_csv(TAB / f"{kind}-frozen-scores.csv", index=False)


if __name__ == "__main__":
    import sys

    for kind in sys.argv[1:]:
        calc(kind)
