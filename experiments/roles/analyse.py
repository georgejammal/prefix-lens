"""Paired estimates. Head choice and sign are fixed before scoring the 66 test pairs."""

import json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "outputs" / "role-attention-v1"
TAB = OUT / "tables"
RAW = OUT / "raw"
TAB.mkdir(exist_ok=True, parents=True)
prompts = json.loads((HERE / "prompts.json").read_text())
dev = 28
names = {"olmo": "OLMo 3 7B", "qwen": "Qwen3.6 27B", "gemma": "Gemma 4 31B"}
labels = np.array([p["names"] for p in prompts[8 * dev :: 8]])
rng = np.random.default_rng(910241)
draws = rng.integers(0, len(labels), (10000, len(labels)))
signs = rng.choice([-1, 1], (20000, len(labels)))
omit = np.stack([~(labels == v).any(1) for v in np.unique(labels)])


def summary(x):
    x = np.asarray(x, dtype=float)
    assert x.shape == (66,)
    lo, hi = np.percentile(x[draws].mean(1), [2.5, 97.5])
    dropped = omit.astype(float) @ x / omit.sum(1)
    return dict(
        value=x.mean(), lo=lo, hi=hi, omit_lo=dropped.min(), omit_hi=dropped.max()
    )


def perm(x):
    return (1 + np.sum(np.abs(signs @ x) >= abs(x.sum()) - 1e-10)) / (len(signs) + 1)


def load(kind):
    root = RAW / kind
    meta = json.loads((root / "meta.json").read_text())
    assert (
        meta["prompt_sha"]
        == hashlib.sha256((HERE / "prompts.json").read_bytes()).hexdigest()
    )
    raw = []
    examples = {}
    for stage in range(3):
        z = {}
        for path in sorted(root.glob(f"{stage}-*.npz")):
            with np.load(path) as f:
                for k in f.files:
                    if k == "example":
                        for i, a in zip(
                            [i for i in f["ids"] if 224 <= i < 232], f[k], strict=True
                        ):
                            examples[stage, int(i)] = a
                    else:
                        z.setdefault(k, []).append(f[k])
        if not z or sum(map(len, z["ids"])) != len(prompts):
            raise RuntimeError((kind, stage, "incomplete"))
        order = np.argsort(np.concatenate(z["ids"]))
        assert np.array_equal(np.concatenate(z["ids"])[order], np.arange(len(prompts)))
        group = {k: np.concatenate(v)[order] for k, v in z.items()}
        assert group["check"].min() > 0.98 and all(
            np.isfinite(v).all() for v in group.values()
        )
        assert group["mass"].min() >= 0 and group["mass"].sum(-1).max() < 1.0001
        raw.append(group)
    assert len(examples) == 24
    for r in json.loads((root / "inputs.json").read_text()):
        key = (r["stage"], r["i"])
        if key in examples:
            att = examples[key]
            assert np.allclose(att.sum(1), 1, atol=1e-5)
            for k, (l, u) in enumerate(r["spans"]):
                assert np.allclose(
                    raw[key[0]]["mass"][key[1], :, k], att[:, l:u].sum(-1), atol=1e-5
                )
    return meta, raw, examples


def by_pair(z):
    # Rows are ordered by country pair, clue order, voice, actor assignment.
    return z.reshape(94, 2, 2, 2, -1).astype(float)


def diff(x):
    return by_pair(x[..., 0] - x[..., 1])


def effect(x):
    return (x[:, :, :, 0] - x[:, :, :, 1]) / 2


def choose(x, ids=None, voice=None):
    D = effect(x[:dev])
    if voice is not None:
        D = D[:, :, voice : voice + 1]
    a = D.mean((0, 1, 2))
    if ids is None:
        ids = np.arange(len(a))
    j = ids[np.abs(a[ids]).argmax()]
    return int(j), int(np.sign(a[j]) or 1)


def score_row(x):
    # x is the signed, frozen preference for the first-mentioned city.
    s = x[dev:, ..., 0]
    D = (s[..., 0] - s[..., 1]) / 2
    wins = (s[..., 0] > 0) & (s[..., 1] < 0)
    ac = ((s[..., 0] > 0).astype(int) + (s[..., 1] < 0).astype(int)) / 2
    return dict(
        effect=D.mean((1, 2)),
        active=D[:, :, 0].mean(1),
        passive=D[:, :, 1].mean(1),
        strict=100 * wins.mean((1, 2)),
        preference=100 * ac.mean((1, 2)),
        paired=100 * (D > 0).mean((1, 2)),
        all_eight=100 * wins.all((1, 2)),
        joint_voice=100 * ((D[:, :, 0] > 0) & (D[:, :, 1] > 0)).mean(1),
        surface=((D[:, :, 0] - D[:, :, 1]) / 2).mean(1),
    )


def ridge(x):
    # Exploratory linear diagnostic. Same number of inputs for the frozen head bank and J++.
    # No input-dependent regularization tuning. Constant columns get a scale floor.
    X = x.reshape(len(prompts), -1)
    n = dev * 8
    X = (X - X[:n].mean(0)) / X[:n].std(0).clip(min=1e-6)
    Y = np.tile([1.0, -1.0], n // 2)
    A = X[:n]
    coeff = np.linalg.solve(A.T @ A + np.eye(X.shape[1]) * n, Y @ A)
    return by_pair(X @ coeff)


def run(kind):
    meta, raw, examples = load(kind)
    heads = meta["heads"]
    fixed = np.array([heads.index(v) for v in meta["selected"]])
    n = meta["maps"]
    assert len(fixed) == n
    att, aq, pq = [diff(row["mass"]) * 100 for row in raw]
    j, a, b, dup = [diff(raw[0][s]) for s in ["jpp", "avg", "prefix", "duplicate"]]
    # At query time, first subtract the logits or attention on the recipient question.
    query = (aq - pq) / 2
    model = (diff(raw[1]["answer"]) - diff(raw[2]["answer"])) / 2
    frames = []
    records = []
    pairs = []

    def record(method, z, description=""):
        for metric, x in score_row(z).items():
            measures = summary(x)
            frames.append(
                dict(
                    model=kind,
                    method=method,
                    source=description,
                    metric=metric,
                    **measures,
                    sign_flip_p=perm(x) if metric == "effect" else np.nan,
                )
            )
            pairs.extend(
                dict(
                    model=kind,
                    method=method,
                    metric=metric,
                    pair="-".join(label),
                    result=v,
                )
                for label, v in zip(labels, x)
            )

    for method, x, ids, voice in [
        ("attention", att, None, None),
        ("active_only", att, None, 0),
        ("selected", att, fixed, None),
        ("question", query, None, None),
        ("J++", j, None, None),
        ("Mean", a, None, None),
        ("Prefix", b, None, None),
        ("Duplicate", dup, None, None),
    ]:
        i, sgn = choose(x, ids, voice)
        idx = (
            meta["selected"][i]
            if method in ["Mean", "Prefix", "Duplicate"]
            else ([i, -1] if method == "J++" else heads[i])
        )
        record(method, x[..., i : i + 1] * sgn, f"{idx[0]}.{idx[1]} x {sgn}")
        records.append(
            dict(
                model=kind,
                method=method,
                slot=i,
                layer=idx[0],
                head=idx[1],
                sign=sgn,
                dev_effect=effect(x[:dev])[..., i].mean() * sgn,
            )
        )
        if method == "attention":
            record("same_head_query", query[..., i : i + 1] * sgn)
        if method == "question":
            record("query_head_pre", att[..., i : i + 1] * sgn)
    record("final answer", model)
    for name, x in [
        ("J++", j),
        ("Mean", a),
        ("Prefix", b),
        ("Duplicate", dup),
        ("Attention", att[..., fixed]),
        ("All heads", att),
        ("Query", query[..., fixed]),
    ]:
        record(name + " ridge", ridge(x))
    for name, x in [
        ("attention", att),
        ("question", query),
        ("J++", j),
        ("Mean", a),
        ("Prefix", b),
    ]:
        train = effect(x[:dev]).mean((0, 1))
        test = effect(x[dev:]).mean((0, 1))
        idx = (
            meta["selected"]
            if name in ["Mean", "Prefix"]
            else [[k, -1] for k in range(n)]
            if name == "J++"
            else heads
        )
        frame = pd.DataFrame(idx, columns=["layer", "head"])
        frame["frozen"] = [v in meta["selected"] for v in idx]
        for part, values in [("dev", train), ("test", test)]:
            frame[part + "_active"], frame[part + "_passive"] = values
            frame[part + "_actor"] = values.mean(0)
            frame[part + "_surface"] = (values[0] - values[1]) / 2
        frame.to_csv(TAB / f"{kind}-{name}-map.csv", index=False)
        if name == "attention":
            print(
                kind,
                len(heads),
                "heads",
                len(fixed),
                "frozen; cos",
                min(r["check"].min() for r in raw),
            )
    metrics = []

    def add(method, metric, v):
        assert len(v) == 528
        metrics.append(
            dict(
                model=kind,
                method=method,
                metric=metric,
                **summary(v.reshape(66, -1).mean(1) * 100),
                count=int(v.sum()),
                den=len(v),
            )
        )

    for method, key in [("Prefix", "prefixrank"), ("J++", "jpprank")]:
        rs = raw[0][key][dev * 8 :].min(1)
        add(method, "both_top10", (rs <= 10).all(1))
        add(method, "either_top10", (rs <= 10).any(1))
        add(method, "both_same_list", (raw[0][key][dev * 8 :] <= 10).all(-1).any(-1))
        add(
            method,
            "actor_better",
            rs[np.arange(528), np.arange(528) % 2]
            < rs[np.arange(528), 1 - np.arange(528) % 2],
        )
    both = []
    for t, q in enumerate(["actor", "recipient"]):
        scores = raw[t + 1]["answer"][dev * 8 :, 0, :]
        ix = (np.arange(528) + t) % 2
        ok = scores[np.arange(528), ix] > scores[np.arange(528), 1 - ix]
        both.append(ok)
        add("Model", q + "_preferred", ok)
        add(
            "Model",
            q + "_first",
            raw[t + 1]["finalrank"][dev * 8 :, 0][np.arange(528), ix] == 1,
        )
    add("Model", "both_preferred", both[0] & both[1])
    for fname, rows in [
        ("summary", frames),
        ("choices", records),
        ("metrics", metrics),
        ("pairs", pairs),
    ]:
        pd.DataFrame(rows).to_csv(TAB / f"{kind}-{fname}.csv", index=False)
    frame = pd.DataFrame(frames)
    print(
        frame.pivot(index="method", columns="metric", values="value")[
            ["active", "passive", "preference", "strict", "paired", "joint_voice"]
        ]
        .round(3)
        .to_string()
    )
    print(
        pd.DataFrame(metrics)[["method", "metric", "count", "den"]].to_string(
            index=False
        )
    )


if __name__ == "__main__":
    import sys

    for kind in sys.argv[1:]:
        run(kind)
