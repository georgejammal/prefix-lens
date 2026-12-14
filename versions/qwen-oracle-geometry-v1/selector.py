"""Replay a coordinate-only selector on per-prompt oracle predictions with five grouped folds."""

import csv
from collections import Counter, defaultdict
from pathlib import Path
import json
import numpy as np
from scipy.spatial import cKDTree
from positions import CASES, INPUT, OUT, unpack, write
from scipy.stats import qmc
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans

SEED = 43793
LAYERS = np.arange(0, 64, 4).clip(max=62)
# Lag codes >=0 are absolute; negative codes are quarters of the observed prefix length.
TOKENS = np.array([0, 1, 2, 3, 4, 6, 8, 12, 16, -1, -2, -3, -4])
LAYERS = np.r_[LAYERS, 62]


def dictionary():
    templates = []
    templates.extend((0, t, t, l, l) for t in TOKENS for l in LAYERS)
    u = qmc.Sobol(d=4, scramble=True, seed=SEED).random_base2(10)
    for family in (1, 2, 3):
        for row in u:
            t, u0 = TOKENS[(row[:2] * len(TOKENS)).astype(int)]
            l, m = LAYERS[(row[2:] * len(LAYERS)).astype(int)]
            if family == 1:
                if l == m:
                    continue
                t, u0 = t, t
                l, m = sorted((l, m))
            elif family == 2:
                if t == u0:
                    continue
                l, m = l, l
            elif t == u0 or l == m:
                continue
            templates.append((family, t, u0, l, m))
    return np.asarray(list(dict.fromkeys(templates)))


def assign(bank, T, templates):
    single, p, q, l, m, dt, dl, family = unpack(bank)
    # A token of error costs as much as eight layers of error in the nearest-pair lookup.
    coords = np.column_stack((p, q, l / 8, m / 8))
    out = np.empty(len(templates), np.int32)
    for fam in range(4):
        mask = templates[:, 0] == fam
        rec = templates[mask]
        t = rec[:, 1:3]
        ts = np.where(t >= 0, np.minimum(t, T - 1), np.rint((-t / 4) * (T - 1)))
        ls = rec[:, 3:] / 8.0
        flip = ts[:, 0] > ts[:, 1]
        ts[flip] = ts[flip, ::-1]
        ls[flip] = ls[flip, ::-1]
        ids = np.flatnonzero(family == fam)
        nearest = cKDTree(coords[ids]).query(np.column_stack((ts, ls)), k=1)[1]
        out[mask] = ids[nearest]
    return out


def folds():
    split = np.zeros(len(CASES), int) - 1
    rng = np.random.default_rng(SEED)
    for task in sorted({c["task"] for c in CASES}):
        groups = defaultdict(list)
        for i, c in enumerate(CASES):
            if c["task"] == task:
                groups[tuple(c["ids"])].append(i)
        for j, idx in enumerate(rng.permutation(len(groups))):
            split[list(groups.values())[idx]] = j % 5
    assert np.all(split >= 0)
    for f in range(5):
        assert not (
            {tuple(c["ids"]) for i, c in enumerate(CASES) if split[i] == f}
            & {tuple(c["ids"]) for i, c in enumerate(CASES) if split[i] != f}
        )
    return split


def fit(X, weights, anchor_hits, method="coverage"):
    # Rows are training targets, columns are position-and-layer templates.
    weights = weights.copy()
    counts = anchor_hits.sum(1).astype(float)
    matrix = X.T.astype(np.float32, order="C")
    used = []
    for step in range(min(260, matrix.shape[0])):
        # Exact marginal gain, then diminishing returns to break ties and finish ordering.
        miss = counts == 0
        score = matrix @ (weights * (miss + 0.001 / (1 + counts))).astype(np.float32)
        if used:
            score[used] = -np.inf
        best = int(np.argmax(score))
        used.append(best)
        counts += matrix[best]
    return used


def choose(candidates, order):
    v = list(range(7))
    seen = set(v)
    for k in order:
        c = int(candidates[k])
        if c not in seen:
            v.append(c)
            seen.add(c)
            if len(v) == 100:
                return v
    for c in range(10000):
        if c not in seen:
            v.append(c)
        if len(v) == 100:
            return v
    raise ValueError("pool too small")


def evaluate():
    templates = dictionary()
    split = folds()
    rng = np.random.default_rng(SEED)
    nslot = len(templates)
    x = []
    anchors = []
    assignments = []
    matrices = []
    tasks = []
    pi = []
    # Shared, fixed low-discrepancy placement comparator across all four families.
    queues = [rng.permutation(np.flatnonzero(templates[:, 0] == k)) for k in range(4)]
    fixed = [
        int(q[j]) for j in range(max(map(len, queues))) for q in queues if j < len(q)
    ]
    first_single = [k for k in fixed if templates[k, 0] == 0]
    fixed_vs = defaultdict(list)
    bins = ["near-near", "near-far", "far-near", "far-far"]
    # Compare the four joint geometries with an equal number of draws (or the available
    # minimum in a prompt). Same seven vanilla anchors in every condition.
    for i, c in enumerate(CASES):
        with np.load(INPUT / f"{i:03d}.npz") as f:
            bank, h = f["bank"], f["hits"]
        a = assign(bank, len(c["ids"]), templates)
        x.append(h[a].T)
        anchors.append(h[:7].T)
        assignments.append(a)
        matrices.append(h)
        tasks.extend([c["task"]] * h.shape[1])
        pi.extend([i] * h.shape[1])
        _, _, _, _, _, dt, dl, fam = unpack(bank)
        reg = [
            np.flatnonzero((fam == 3) & t & l)
            for t in [dt <= 2, dt > 2]
            for l in [dl <= 8, dl > 8]
        ]
        budget = min([93] + list(map(len, reg)))
        # On prompts with sparse bins, fill the same remaining slots in all four
        # arms from disjoint singletons. All four produce exactly 100 readouts.
        available_singles = np.flatnonzero((fam == 0) & (np.arange(len(h)) >= 7))
        extra = np.random.default_rng(SEED + 90000 + i).choice(
            available_singles, 93 - budget, replace=False
        )
        common = h[np.r_[np.arange(7), extra]].any(0)
        for j, (name, ids) in enumerate(zip(bins, reg)):
            gr = np.random.default_rng(SEED + 3 * i + j)
            vals = []
            for trial in range(32):
                vals.append(
                    (common | h[gr.choice(ids, budget, replace=False)].any(0)).mean()
                )
            fixed_vs[name].append(np.mean(vals))
    X = np.vstack(x)
    anchor = np.vstack(anchors)
    pi = np.array(pi)
    tasks = np.asarray(tasks)
    results = {
        k: [None] * len(CASES)
        for k in (
            "fixed geometry",
            "fixed singles",
            "fitted geometry",
            "prompt-conditioned geometry",
        )
    }
    chosen_families = []
    for f in range(5):
        tr = split[pi] != f
        tc = Counter(CASES[i]["task"] for i in np.where(split != f)[0])
        weights = np.asarray(
            [1 / (tc[t] * len(CASES[j]["labels"])) for t, j in zip(tasks[tr], pi[tr])]
        )
        order = fit(X[tr], weights, anchor[tr])
        # Group similar visible prompts using only training-fold token IDs.
        # Blend local and global fitting weights equally for small clusters.
        docs = [" ".join(map(str, c["ids"])) for c in CASES]
        train_ix = np.flatnonzero(split != f)
        test_ix = np.flatnonzero(split == f)
        tf = TfidfVectorizer(
            token_pattern=r"(?u)\b\d+\b", ngram_range=(1, 2), sublinear_tf=True
        )
        v = tf.fit_transform([docs[i] for i in train_ix])
        grouping = KMeans(n_clusters=8, random_state=SEED, n_init=10).fit(v)
        clusters = np.empty(len(CASES), int)
        clusters[train_ix] = grouping.labels_
        clusters[test_ix] = grouping.predict(tf.transform([docs[i] for i in test_ix]))
        local_order = {}
        for group in set(clusters[test_ix]):
            local = clusters[pi[tr]] == group
            blend = weights / weights.sum() + weights * local / (weights[local].sum())
            local_order[group] = fit(X[tr], blend, anchor[tr])
        for i in np.flatnonzero(split == f):
            for name, o in [
                ("fixed geometry", fixed),
                ("fixed singles", first_single),
                ("fitted geometry", order),
                ("prompt-conditioned geometry", local_order[clusters[i]]),
            ]:
                ix = choose(assignments[i], o)
                results[name][i] = matrices[i][ix].any(0)
    rows = []
    for name, vals in {**results, **fixed_vs}.items():
        observation = np.array([np.mean(v) for v in vals])
        ct = np.array([c["task"] for c in CASES])
        means = {t: observation[ct == t].mean() for t in sorted(set(ct))}
        for t, value in [("macro", np.mean(list(means.values()))), *means.items()]:
            rows.append(dict(selector=name, task=t, recall10=round(100 * value, 5)))
    write("geometry-selectors.csv", rows)
    print("templates", len(templates), "oracle-label training per fold; macro:")
    print([r for r in rows if r["task"] == "macro"])
    # Paired prompt-stratified bootstrap conditional on the fitted fold rankings.
    refs = Path(__file__).resolve().parents[2] / "outputs/qwen-prefix100-v1/prompts"
    uniform = []
    for i in range(len(CASES)):
        with np.load(refs / f"{i:03d}.npz") as f:
            j = f["names"].tolist().index("full/10000/uniform")
            uniform.append(f["hits"][f["chosen"][j]].any(0).mean())

    def interval(diff):
        samples = []
        for t in sorted(set(ct)):
            v = diff[ct == t]
            samples.append(v[rng.integers(0, len(v), size=(4000, len(v)))].mean(1))
        return np.round(np.quantile(np.mean(samples, 0) * 100, [0.025, 0.975]), 3)

    for method in ("fitted geometry", "prompt-conditioned geometry"):
        print(
            method,
            "minus uniform CI",
            interval(np.array([v.mean() for v in results[method]]) - uniform),
        )
    write(
        "selector-prompt-recall.csv",
        [
            dict(
                index=i,
                task=ct[i],
                fold=split[i],
                **{k: round(100 * v[i].mean(), 6) for k, v in results.items()},
                reference_uniform=round(100 * uniform[i], 6),
            )
            for i in range(len(CASES))
        ],
    )
    print(
        "far-far minus near-near CI",
        interval(np.array(fixed_vs["far-far"]) - fixed_vs["near-near"]),
    )


if __name__ == "__main__":
    evaluate()
