"""Estimate role accuracy beyond word recovery, with stronger vocabulary controls."""

from compare import *


def extra(model, group):
    meta, raw, items = pack(model, group)
    e = raw[0]
    idx = pd.read_csv(TAB / f"{model}-main-selected.csv")
    keep = [meta["heads"].index([r.layer, r.head]) for r in idx.itertuples()]
    a = e["mass"][:, keep, :].astype(float)
    X = e["prefix"].astype(float)
    Z = e["jpp"].astype(float)
    n = len(keep)

    def flattened(mat):
        return mat.reshape(len(X), -1)

    logits = np.concatenate([flattened(X), flattened(Z)], 1)
    ratio = diff(a / a.sum(-1, keepdims=True).clip(1e-20))
    feats = {
        "both J++ logits": by_pair(Z),
        "both Prefix logits": by_pair(X),
        "both methods and countries": by_pair(logits),
        "country gaps pooled": by_pair(np.concatenate([diff(X), diff(Z)], -1)),
        "both city masses": by_pair(a),
        "total mass only": by_pair(a.sum(-1)),
        "raw selected": diff(a),
        "relative": ratio,
        "both methods and attention": by_pair(
            np.column_stack([logits, flattened(ratio)])
        ),
    }
    S = pd.read_csv(TAB / f"{model}-{group}-scores.csv")
    targets = np.array([1 - 2 * u["rev"] for u in items[224:]])
    acc = {
        m: (S[m].values * targets > 0)
        for m in [
            "Prefix",
            "JPP",
            "Trigram",
            "BestRelative",
            "Raw single",
            "Question single",
            "Model",
            "SelectedRelative",
        ]
    }
    vals = []
    for key, F in feats.items():
        score = ridge(F)[28:].flatten()
        acc[key] = score * targets > 0
        vals.append(
            dict(
                model=model,
                group=group,
                method=key,
                features=F.shape[-1],
                **summary(100 * acc[key].reshape(66, 8).mean(1)),
            )
        )
    assert (acc["relative"] == acc["BestRelative"]).all()
    # Compare methods on exactly the same events. This subset has been selected using Prefix.
    both = (e["prefixrank"][224:].min(axis=1) <= 10).all(1)
    sub = []
    for tag, take in [
        ("all", np.ones(528, dtype=bool)),
        ("both countries", both),
        ("missing one or both", ~both),
    ]:
        N = take.reshape(66, 8).sum(1)
        den = N[draws].sum(1)
        for key, x in acc.items():
            h = (x & take).reshape(66, 8).sum(1)
            conf = 100 * h[draws].sum(1) / np.maximum(1, den)
            lo, hi = (
                np.percentile(conf[den > 0], [2.5, 97.5]) if N.sum() else [np.nan] * 2
            )
            sub.append(
                dict(
                    model=model,
                    group=group,
                    subset=tag,
                    method=key,
                    hits=h.sum(),
                    n=take.sum(),
                    pairs=(N > 0).sum(),
                    pct=100 * h.sum() / N.sum() if N.sum() else np.nan,
                    lo=lo,
                    hi=hi,
                )
            )
    # Record paired improvements for the expanded vocabulary control.
    for key in [
        "both methods and countries",
        "both methods and attention",
        "raw selected",
        "both city masses",
        "total mass only",
        "SelectedRelative",
    ]:
        delta = 100 * (acc["relative"].astype(float) - acc[key]).reshape(66, 8).mean(1)
        vals.append(
            dict(
                model=model,
                group=group,
                method="relative minus " + key,
                features=n,
                **summary(delta),
            )
        )
    return vals, sub


if __name__ == "__main__":
    allv = []
    alls = []
    for model in names:
        for group in ["main", "transfer"]:
            v, s = extra(model, group)
            allv += v
            alls += s
    df = pd.DataFrame(allv)
    df.to_csv(TAB / "robustness.csv", index=False)
    da = pd.DataFrame(alls)
    da.to_csv(TAB / "subset.csv", index=False)
    print(df.pivot(index="method", columns=["model", "group"], values="value").round(1))
    print(
        da[da.subset == "both countries"]
        .pivot(index="method", columns=["model", "group"], values="pct")
        .round(1)
    )
