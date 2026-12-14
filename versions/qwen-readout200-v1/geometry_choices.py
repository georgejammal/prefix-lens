"""Extend earlier geometry schedules to 200, keeping each method's previous 100."""

import sys
from collections import Counter
from pathlib import Path
import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "qwen-oracle-geometry-v1"))
from selector import CASES, INPUT, OUT, SEED, assign, choose, dictionary, fit, folds
from angle_selector import expanded


def longer(a, order, fallback):
    # Preserve the entire earlier policy, including its deterministic fallback if used.
    picks = choose(a, order)
    seen = set(picks)
    for source in (a[order], fallback):
        for j in source:
            if j not in seen:
                picks.append(j)
                seen.add(j)
                if len(picks) == 200:
                    return picks
    raise ValueError("Too few eligible candidates")


def main():
    slots = dictionary()
    fold = folds()
    rng = np.random.default_rng(SEED)
    fixedq = [rng.permutation(np.flatnonzero(slots[:, 0] == k)) for k in range(4)]
    fixed = [q[j] for j in range(max(map(len, fixedq))) for q in fixedq if j < len(q)]
    single = [k for k in fixed if slots[k, 0] == 0]
    A = [[], [], []]
    H = []
    anchor = []
    pi = []
    tasks = []
    banks = []
    for i, c in enumerate(CASES):
        with np.load(INPUT / f"{i:03d}.npz") as f:
            b, h = f["bank"], f["hits"]
        with np.load(OUT / "prompts" / f"{i:03d}.npz") as f:
            angles = f["jpp"]
        T = len(c["ids"])
        for grp, a in zip(A, [assign(b, T, slots), *expanded(b, T, slots, angles)]):
            grp.append(a)
        banks.append(b)
        H.append(h)
        anchor.append(h[:7].T)
        pi.extend([i] * h.shape[1])
        tasks.extend([c["task"]] * h.shape[1])
    pi = np.array(pi)
    tasks = np.array(tasks)
    anchor = np.vstack(anchor)
    names = [
        "fixed_geometry",
        "fixed_singles",
        "fitted_geometry_cv",
        "prompt_geometry_cv",
        "expanded_geometry_cv",
        "endpoint_cosine_cv",
    ]
    index = np.empty((len(CASES), len(names), 200), np.int16)
    docs = [" ".join(map(str, c["ids"])) for c in CASES]
    X = [np.vstack([h[a].T for a, h in zip(one, H)]) for one in A]
    for g in range(5):
        tr = fold[pi] != g
        train = np.flatnonzero(fold != g)
        test = np.flatnonzero(fold == g)
        counts = Counter(CASES[i]["task"] for i in train)
        weight = np.array(
            [
                1 / (counts[t] * len(CASES[j]["labels"]))
                for t, j in zip(tasks[tr], pi[tr])
            ]
        )
        orders = [fit(x[tr], weight, anchor[tr]) for x in X]
        tf = TfidfVectorizer(
            token_pattern=r"(?u)\b\d+\b", ngram_range=(1, 2), sublinear_tf=True
        )
        grouping = KMeans(n_clusters=8, random_state=SEED, n_init=10).fit(
            tf.fit_transform([docs[k] for k in train])
        )
        cluster = np.empty(len(CASES), int)
        cluster[train] = grouping.labels_
        cluster[test] = grouping.predict(tf.transform([docs[k] for k in test]))
        local = {}
        for k in set(cluster[test]):
            inside = cluster[pi[tr]] == k
            w = weight / weight.sum() + weight * inside / weight[inside].sum()
            local[k] = fit(X[0][tr], w, anchor[tr])
        for i in test:
            sets = [
                (0, fixed),
                (0, single),
                (0, orders[0]),
                (0, local[cluster[i]]),
                (1, orders[1]),
                (2, orders[2]),
            ]
            for j, (k, order) in enumerate(sets):
                fallback = (
                    np.flatnonzero(banks[i][:, 1] < 0) if j == 1 else np.arange(10000)
                )
                index[i, j] = longer(A[k][i], order, fallback)
                assert len(np.unique(index[i, j])) == 200
    np.savez_compressed(
        HERE / "geometry-picks.npz", names=names, index=index, fold=fold
    )
    for j, name in enumerate(names):
        by = {}
        for i, c in enumerate(CASES):
            h = H[i][index[i, j]]
            by.setdefault(c["task"], []).append(
                [h[:k].any(0).mean() for k in (100, 200)]
            )
        print(name, np.mean([np.mean(v, 0) for v in by.values()], 0) * 100)


if __name__ == "__main__":
    main()
