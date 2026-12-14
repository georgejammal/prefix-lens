"""Small gradient-boosted decision trees to rank the cached, target-free readouts.
A word is represented by its pattern of evidence, never by an ID or a training label.
No extra unembedding is needed to rerank the 128-word shortlist at each chosen row.
"""

import numpy as np

WIDTH = 128
DESCRIPTORS = [
    "log_rank",
    "top10",
    "support",
    "top1",
    "current",
    "previous",
    "mixture",
    "single",
    "logit",
    "gap",
    "depth",
    "lag",
    "in_prefix",
    "norm",
    "variability",
    "concentration",
]


def evidence(ids, vals, trace, tokens, norms):
    assert ids.shape == (200, 1000)
    words = ids[:, :WIDTH]
    val = vals[:, :WIDTH].astype(np.float32)
    types, group = np.unique(words, return_inverse=True)
    group = group.reshape(words.shape)
    flat = group.reshape(-1)
    n = len(types)
    rank = np.broadcast_to(1 + np.arange(WIDTH), group.shape)
    base = -np.log(rank)

    def maximum(y, valid=None, fill=-6.0):
        if valid is not None:
            y = np.where(valid[:, None], y, fill)
        a = np.full(n, fill, dtype=np.float32)
        np.maximum.at(a, flat, y.ravel())
        return a

    def sumby(y):
        return np.bincount(
            flat, weights=np.broadcast_to(y, group.shape).ravel(), minlength=n
        )

    freq = sumby(1.0)
    top = sumby(rank <= 10)
    best = maximum(base)
    gap = (val - val[:, :1]) / np.maximum(0.1, val[:, :1] - val[:, -1:])
    depth = trace[:, 2] / max(1, trace[:, 2].max())
    lag = (len(tokens) - 1 - trace[:, 1]) / len(tokens)
    scale = (1.0 / rank) ** 0.5
    weight = sumby(scale)
    avg = sumby(val) / freq
    features = np.stack(
        [
            best,
            np.log1p(top),
            np.log1p(freq),
            np.log1p(sumby(rank == 1)),
            maximum(base, trace[:, 0] == 0),
            maximum(base, trace[:, 0] != 0),
            maximum(base, trace[:, 0] == 2),
            maximum(base, trace[:, 0] != 2),
            maximum(val, fill=-1000.0),
            maximum(gap),
            sumby(depth[:, None] * scale) / weight,
            sumby(lag[:, None] * scale) / weight,
            np.isin(types, tokens),
            np.log(np.maximum(1e-10, norms[types])),
            np.maximum(0, sumby(val * val) / freq - avg**2) ** 0.5,
            weight / freq,
        ],
        axis=1,
    ).astype(np.float32)
    assert (
        features.shape == (len(types), len(DESCRIPTORS)) and np.isfinite(features).all()
    )
    return features, types, group


def targets(words, labels, baseline):
    # Focus learning on concepts not already covered by the preserved seven lists.
    y = np.zeros(len(words), np.float32)
    for ids in labels.values():
        if np.isin(baseline, ids).any():
            continue
        pos = np.isin(words, ids)
        if pos.any():
            y[pos] = 1 / pos.sum()
    return y


def prepare(features, types, labels, baseline, seed):
    y = targets(types, labels, baseline)
    positives = np.flatnonzero(y > 0)
    negatives = np.flatnonzero(y == 0)
    rng = np.random.default_rng(seed)
    neg = rng.choice(negatives, size=min(640, len(negatives)), replace=False)
    use = np.concatenate([positives, neg])
    wt = np.where(y[use] > 0, y[use] / max(1.0, y.sum()), 1.0 / len(neg))
    return features[use], (y[use] > 0).astype(float), wt


def fit_tree(samples, rounds=20, depth=2):
    """Bin-quantized, regularized logistic boosting with shallow binary trees."""
    X, y, wt = [np.concatenate(t) for t in zip(*samples)]
    assert wt.sum() > 0 and (y > 0).any()
    wt = wt / wt.sum() * len(samples) * 2
    cuts = [
        np.unique(
            np.quantile(
                col,
                [
                    0.02,
                    0.06,
                    0.12,
                    0.2,
                    0.35,
                    0.5,
                    0.65,
                    0.8,
                    0.90,
                    0.95,
                    0.98,
                    0.99,
                    0.995,
                    0.999,
                ],
            )
        )
        for col in X.T
    ]
    bins = np.stack(
        [np.searchsorted(c, col, side="left") for c, col in zip(cuts, X.T)]
    ).astype(np.int32)
    base = float(np.log((wt @ y + 0.5) / (wt @ (1 - y) + 0.5)))
    pred = np.full(len(y), base)
    trees = []

    def split(rows, level):
        g, h = gvec[rows].sum(), hvec[rows].sum()
        leaf = float(np.clip(0.20 * g / (h + 0.45), -0.55, 0.55))
        if level >= depth or len(rows) < 100 or h < 0.3:
            pred[rows] += leaf
            return leaf
        best = 0.0
        winner = None
        for j, b in enumerate(bins):
            m = len(cuts[j]) + 1
            left_g = np.bincount(b[rows], weights=gvec[rows], minlength=m).cumsum()[:-1]
            left_h = np.bincount(b[rows], weights=hvec[rows], minlength=m).cumsum()[:-1]
            gain = (
                left_g**2 / (left_h + 0.45)
                + (g - left_g) ** 2 / (h - left_h + 0.45)
                - g * g / (h + 0.45)
            )
            gain[(left_h < 0.13) | (h - left_h < 0.13)] = -np.inf
            k = int(gain.argmax())
            if gain[k] > best:
                best = float(gain[k])
                winner = (j, k)
        if winner is None:
            pred[rows] += leaf
            return leaf
        j, k = winner
        left = bins[j, rows] <= k
        return [
            j,
            float(cuts[j][k]),
            split(rows[left], level + 1),
            split(rows[~left], level + 1),
        ]

    for _ in range(rounds):
        p = 1 / (1 + np.exp(-pred))
        gvec = wt * (y - p)
        hvec = wt * p * (1 - p)
        trees.append(split(np.arange(len(y)), 0))
    return {"base": base, "trees": trees, "features": DESCRIPTORS}


def apply_tree(model, X):
    assert model["features"] == DESCRIPTORS

    def apply(node):
        if not isinstance(node, list):
            return node
        j, k, a, b = node
        return np.where(X[:, j].astype(float) <= k, apply(a), apply(b))

    return (
        model["base"] + sum(apply(tree) for tree in model["trees"]) + np.zeros(len(X))
    )


def ranked(ids, group, order, score, amount, unique):
    """Reorder within each readout. Preserve the first seven lists exactly."""
    assert len(order) == 100 and np.array_equal(order[:7], np.arange(7))
    src = ids[order]
    q = -np.log(np.arange(1, WIDTH + 1))[None, :] + amount * score[group[order]]
    rearrange = np.argsort(-q, axis=1, kind="stable")
    chosen = np.take_along_axis(src[:, :WIDTH], rearrange, axis=1)
    chosen[:7] = src[:7, :WIDTH]
    if not unique:
        return chosen[:, :10]
    seen = np.zeros(int(ids.max()) + 1, dtype=bool)
    out = []
    for j, row in enumerate(chosen):
        if j < 7:
            take = row[:10]
        else:
            take = row[~seen[row]][:10]
            if len(take) < 10:
                extra = src[j, WIDTH:]
                take = np.concatenate([take, extra[~seen[extra]][: 10 - len(take)]])
        assert len(take) == 10
        seen[take] = True
        out.append(take)
    return np.array(out)
