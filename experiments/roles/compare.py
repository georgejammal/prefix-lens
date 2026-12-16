"""Post-hoc salience controls. One score per event. The classifier sees no test twins."""

import numpy as np
import pandas as pd
from collections import Counter
from analyse import *


def pack(m, group):
    meta, orig, _ = load(m)
    if group == "main":
        return meta, orig, prompts
    root = OUT / "transfer" / m
    t = json.loads((HERE / "transfer-prompts.json").read_text())
    other = json.loads((root / "meta.json").read_text())
    assert (
        other["prompt_sha"]
        == hashlib.sha256((HERE / "transfer-prompts.json").read_bytes()).hexdigest()
    )
    assert other["selected"] == meta["selected"] and other["heads"] == meta["heads"]
    extra = []
    for stage in range(3):
        pieces = defaultdict(list)
        for f in sorted(root.glob(f"{stage}-*.npz")):
            with np.load(f) as z:
                for k in z.files:
                    if k != "example":
                        pieces[k].append(z[k])
        order = np.argsort(np.concatenate(pieces["ids"]))
        assert np.array_equal(np.concatenate(pieces["ids"])[order], np.arange(224, 752))
        item = {
            k: np.concatenate([orig[stage][k][:224], np.concatenate(v)[order]])
            for k, v in pieces.items()
        }
        assert item["check"].min() > 0.98 and all(
            np.isfinite(z).all() for z in item.values()
        )
        extra.append(item)
    assert all(x["id"] == k + 224 for k, x in enumerate(t))
    return meta, extra, prompts[:224] + t


from collections import defaultdict


def lexical(rows):
    X = []
    for ev in rows:
        words = ev["event"].lower().replace(".", " .").split()
        X.append(Counter(tuple(words[i : i + 3]) for i in range(len(words) - 2)))
    feats = sorted(set().union(*(c.keys() for c in X[:224])))
    return by_pair(np.array([[c[f] for f in feats] for c in X]))


def describe(A):
    # x is the signed, frozen preference for the first-mentioned source city.
    x = A[dev:, ..., 0]
    correct = x * np.array([1, -1]) > 0
    # Holding both city names and the grammatical subject fixed, change only the verb construction.
    pair = np.stack([x[:, :, 0, 0] > x[:, :, 1, 1], x[:, :, 1, 0] > x[:, :, 0, 1]], -1)
    both = np.stack(
        [
            correct[:, :, 0, 0] & correct[:, :, 1, 1],
            correct[:, :, 1, 0] & correct[:, :, 0, 1],
        ],
        -1,
    )
    return {
        "single": correct.mean((1, 2, 3)) * 100,
        "reverse": correct.all(-1).mean((1, 2)) * 100,
        "aligned": (x[:, :, :, 0] > x[:, :, :, 1]).mean((1, 2)) * 100,
        "source": both.mean((1, 2)) * 100,
        "fixed_subject_shift": pair.mean((1, 2)) * 100,
        "eight": correct.all((1, 2, 3)) * 100,
        "first_form": correct[:, :, 0].mean((1, 2)) * 100,
        "second_form": correct[:, :, 1].mean((1, 2)) * 100,
    }


def read(kind, group):
    meta, raw, rows = pack(kind, group)
    fixed = np.array([meta["heads"].index(v) for v in meta["selected"]])
    z = raw[0]["mass"].astype(float)
    ratio = diff(z / np.maximum(z.sum(-1, keepdims=True), 1e-20))
    logodds = diff(np.log(z.clip(1e-20)))
    layers = np.array([l for l, h in meta["heads"]])
    E = diff(z)
    JA, ME, PR, DU = [diff(raw[0][s]) for s in ["jpp", "avg", "prefix", "duplicate"]]
    AQ, PQ = [diff(r["mass"]) for r in raw[1:]]
    final = [diff(r["answer"]) for r in raw[1:]]
    target = np.tile(np.array([1.0, -1.0]), len(rows) // 2)
    baselines = dict(
        Surface=by_pair(
            np.array(
                [(-1 if r["voice"] in ["passive", "inverse"] else 1) for r in rows]
            )
            * target
        ),
        Trigram=ridge(lexical(rows)),
    )
    # Orient one score using the development set. No test reversal is used at prediction.
    for name, u in [
        ("Raw", E),
        ("JPP", JA),
        ("Prefix", PR),
        ("Question", (AQ - PQ) / 2),
    ]:
        slot, sign = choose(u)
        baselines[name + " single"] = u[..., slot : slot + 1] * sign
    feats = {
        "Raw": E,
        "Relative": ratio,
        "LogRatio": logodds,
        "FirstFive": ratio[..., layers < 5],
        "SelectedRelative": ratio[..., fixed],
        "SelectedRaw": E[..., fixed],
        "JPP": JA,
        "Prefix": PR,
        "Mean": ME,
        "Duplicate": DU,
        "Question": (AQ - PQ) / 2,
    }
    # Equal feature-count control. Rank by absolute mixed-voice role effect on dev only.
    k = meta["maps"]
    trained = np.argsort(-np.abs(effect(ratio[:dev]).mean((0, 1, 2))), kind="stable")[
        :k
    ]
    feats["BestRelative"] = ratio[..., trained]
    baselines.update({key: ridge(u) for key, u in feats.items()})
    baselines["Model"] = (final[0] - final[1]) / 2
    heads = np.array(meta["heads"])
    out = []
    pairs = []
    records = {}
    for name, A in baselines.items():
        records[name] = A[dev:].reshape(-1)
        for typ, v in describe(A).items():
            out.append(
                dict(model=kind, group=group, method=name, metric=typ, **summary(v))
            )
            pairs.extend(
                dict(
                    model=kind,
                    group=group,
                    pair="-".join(p),
                    method=name,
                    metric=typ,
                    value=t,
                )
                for p, t in zip(labels, v)
            )
    # Inspect the frozen model's own preference on the two independent queries.
    first = final[0][dev:, ..., 0] * np.array([1.0, -1.0]) > 0
    second = final[1][dev:, ..., 0] * np.array([-1.0, 1.0]) > 0
    for flag, x in [
        ("single", first & second),
        ("first_only", first),
        ("second_only", second),
    ]:
        out.append(
            dict(
                model=kind,
                group=group,
                method="Final both",
                metric=flag,
                **summary(x.mean((1, 2, 3)) * 100),
            )
        )
    for name in [
        "JPP",
        "Prefix",
        "Raw",
        "Relative",
        "LogRatio",
        "BestRelative",
        "SelectedRelative",
        "SelectedRaw",
        "FirstFive",
        "Trigram",
        "Question",
    ]:
        for control in ["JPP", "Prefix", "Trigram"]:
            if control == name:
                continue
            v = (
                describe(baselines[name])["single"]
                - describe(baselines[control])["single"]
            )
            out.append(
                dict(
                    model=kind,
                    group=group,
                    method=name,
                    metric="vs " + control,
                    **summary(v),
                    p=perm(v),
                )
            )
        S = records[name].reshape(66, -1) * np.array([1, -1] * 4)
        positive = (S > 0).mean(1) * 100
        negative = (S < 0).mean(1) * 100
        v = (
            (positive + negative).mean() + signs @ (positive - negative) / len(negative)
        ) / 2
        out.append(
            dict(
                model=kind,
                group=group,
                method=name,
                metric="shuffle",
                value=v.mean(),
                lo=np.quantile(v, 0.025),
                hi=np.quantile(v, 0.975),
                p=(1 + (v >= positive.mean() - 1e-9).sum()) / (len(v) + 1),
            )
        )
    frame = pd.DataFrame(out)
    frame.to_csv(TAB / f"{kind}-{group}-compare.csv", index=False)
    pd.DataFrame(pairs).to_csv(TAB / f"{kind}-{group}-units.csv", index=False)
    pd.DataFrame(dict(event_id=np.arange(224, 752), **records)).to_csv(
        TAB / f"{kind}-{group}-scores.csv", index=False
    )
    print(
        kind,
        group,
        frame[
            frame.metric.isin(
                ["single", "source", "aligned", "eight", "first_form", "second_form"]
            )
        ]
        .pivot(index="method", columns="metric", values="value")
        .round(2)
        .to_string(),
    )


if __name__ == "__main__":
    import sys

    for kind in sys.argv[2:]:
        read(kind, sys.argv[1])
