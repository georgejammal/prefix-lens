"""Decoding a sentence requires recovering the assignment of roles.
All fits are limited to split=train. The kernel contains only prompt-derived features.
"""

import numpy as np, re, json
from collections import Counter, defaultdict
from pathlib import Path


def text_gram(rows, n=1):
    # Surface baselines have access to the same prompt, with no model states.
    vec = []
    for r in rows:
        w = re.findall(r"\w+", r["prompt"].lower())
        vec.append(
            Counter(
                tuple(w[i : i + d])
                for d in range(1, n + 1)
                for i in range(len(w) + 1 - d)
            )
        )
    names = sorted({v for row in vec for v in row})
    x = np.array([[d.get(k, 0) for k in names] for d in vec], np.float64)
    return x @ x.T


def centered(K, it):
    # Estimate feature means on training prompts only.
    K = np.asarray(K, dtype=np.float64)
    v = K[:, it].mean(1)
    k = K - v[:, None] - v[None, :] + v[it].mean()
    norm = np.sqrt(np.diag(k).clip(min=1e-14))
    return k / norm[:, None] / norm[None, :]


def fit_predict(K, rows, power=2, alpha=0.03):
    train = np.array([i for i, r in enumerate(rows) if r["split"] == "train"])
    test = np.array([i for i, r in enumerate(rows) if r["split"] != "train"])
    # The output vocabulary is fixed using the calibration examples only.
    words = [sorted({rows[i]["roles"][k] for i in train}) for k in range(3)]
    assert words[0] == words[2]
    Y = np.concatenate(
        [
            np.equal.outer([rows[i]["roles"][k] for i in train], ws) * 1.0
            for k, ws in enumerate(words)
        ],
        axis=1,
    )
    G = centered(K, train)
    if power == 2:
        G = 0.5 * (G + G * G)
    W = np.linalg.solve(G[np.ix_(train, train)] + alpha * np.eye(len(train)), Y)
    scores = G[np.ix_(test, train)] @ W
    slices = np.split(scores, np.cumsum(list(map(len, words)))[:-1], axis=1)
    decoded = np.stack(
        [np.asarray(ws)[sc.argmax(1)] for ws, sc in zip(words, slices)], axis=1
    )
    # No gold concepts, partner prompt or reversal rule enters the prediction.
    preds = [dict(id=rows[i]["id"], words=list(pred)) for pred, i in zip(decoded, test)]
    return words, slices, preds


def report(preds, rows):
    truth = {x["id"]: x for x in rows}
    assert set(truth) == {p["id"] for p in preds} | {
        x["id"] for x in rows if x["split"] == "train"
    }
    parts = defaultdict(list)
    pairs = defaultdict(list)
    for p in preds:
        r = truth[p["id"]]
        y = r["roles"]
        pred = p["words"]
        score = [int(t == v) for t, v in zip(y, pred, strict=True)]
        row = score + [
            int(pred == y),
            int(sorted(pred) == sorted(y)),
            int(pred == y[::-1]),
            int(pred[0] == pred[2]),
        ]
        parts[r["split"]].append(row)
        pairs[r["split"], r["pair"]].append(int(pred == y))
    assert all(len(v) == 2 for v in pairs.values())
    return {
        part: dict(
            n=len(vals),
            **dict(
                zip(
                    [
                        "agent",
                        "verb",
                        "patient",
                        "sentence",
                        "unordered",
                        "reversed",
                        "repeated",
                    ],
                    np.sum(vals, axis=0).tolist(),
                )
            ),
            both=sum(all(v) for (s, k), v in pairs.items() if s == part),
        )
        for part, vals in parts.items()
    }


def controls(rows):
    out = {}
    for n, k in [(1, "words"), (2, "bigrams"), (3, "trigrams")]:
        K = text_gram(rows, n)
        for d in [1, 2]:
            _, _, p = fit_predict(K, rows, d)
            out[f"{k}-{d}"] = report(p, rows)
    return out


if __name__ == "__main__":
    d = Path(__file__).parent
    rows = json.loads((d / "srcdata/sentences.json").read_text())
    ctrl = controls(rows)
    for k, v in ctrl.items():
        print(k, [(part, r["sentence"], r["both"]) for part, r in v.items()])
    (d / "srcdata/controls.json").write_text(json.dumps(ctrl, indent=1) + "\n")
