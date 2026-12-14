"""Ablate endpoint angle versus an equally sized geometry-only template bank."""

from collections import Counter
import numpy as np
from scipy.spatial import cKDTree
from selector import (
    CASES,
    INPUT,
    OUT,
    SEED,
    dictionary,
    assign,
    folds,
    choose,
    fit,
    unpack,
    write,
)


def expanded(bank, T, templates, cosine):
    # The original nearest candidate, plus three alternatives among the nearest eight.
    exact = assign(bank, T, templates)
    idsA = [exact]
    idsB = [exact]
    _, p, q, l, m, _, _, family = unpack(bank)
    coords = np.column_stack((p, q, l / 8, m / 8))
    subA = []
    subB = []
    for fam in (1, 2, 3):
        mask = templates[:, 0] == fam
        t = templates[mask, 1:3]
        ts = np.where(t >= 0, np.minimum(t, T - 1), np.rint((-t / 4) * (T - 1)))
        ls = templates[mask, 3:] / 8.0
        flip = ts[:, 0] > ts[:, 1]
        ts[flip] = ts[flip, ::-1]
        ls[flip] = ls[flip, ::-1]
        ids = np.flatnonzero(family == fam)
        closest = ids[cKDTree(coords[ids]).query(np.column_stack((ts, ls)), k=8)[1]]
        rank = np.argsort(cosine[closest], axis=1, kind="stable")
        subA.append(closest[:, [1, 4, 7]])
        subB.append(np.take_along_axis(closest, rank[:, [0, 3, 7]], axis=1))
    return [np.r_[exact, np.vstack(x).flatten()] for x in (subA, subB)]


def main():
    slots = dictionary()
    fold = folds()
    pi = []
    anchor = []
    hh = []
    aa = [[], []]
    tasks = []
    for i, c in enumerate(CASES):
        with np.load(INPUT / f"{i:03d}.npz") as f:
            bank, h = f["bank"], f["hits"]
        with np.load(OUT / "prompts" / f"{i:03d}.npz") as f:
            cosine = f["jpp"]
        for group, ids in zip(aa, expanded(bank, len(c["ids"]), slots, cosine)):
            group.append(ids)
        hh.append(h)
        anchor.append(h[:7].T)
        pi.extend([i] * h.shape[1])
        tasks.extend([c["task"]] * h.shape[1])
    pi = np.array(pi)
    tasks = np.array(tasks)
    anchor = np.vstack(anchor)
    ct = np.array([c["task"] for c in CASES])
    total = []
    scores = {}
    for name, a in zip(("expanded geometry", "geometry and endpoint cosine"), aa):
        X = np.vstack([h[ids].T for h, ids in zip(hh, a)])
        case_scores = np.zeros(len(CASES))
        for f in range(5):
            tr = fold[pi] != f
            counts = Counter(ct[fold != f])
            w = np.array(
                [
                    1 / (counts[t] * len(CASES[k]["labels"]))
                    for t, k in zip(tasks[tr], pi[tr])
                ]
            )
            order = fit(X[tr], w, anchor[tr])
            for i in np.flatnonzero(fold == f):
                pick = choose(a[i], order)
                case_scores[i] = hh[i][pick].any(0).mean()
        scores[name] = case_scores
        by = {t: case_scores[ct == t].mean() for t in sorted(set(ct))}
        for t, s in [("macro", np.mean(list(by.values()))), *by.items()]:
            total.append(dict(selector=name, task=t, recall10=round(100 * s, 6)))
    write("angle-selector.csv", total)
    print([r for r in total if r["task"] == "macro"])
    delta = scores["geometry and endpoint cosine"] - scores["expanded geometry"]
    rng = np.random.default_rng(SEED)
    boot = []
    for t in sorted(set(ct)):
        v = delta[ct == t]
        boot.append(v[rng.integers(0, len(v), (4000, len(v)))].mean(1))
    print(
        "angle minus expanded geometry, conditional bootstrap interval",
        100 * np.quantile(np.mean(boot, axis=0), [0.025, 0.975]),
    )


if __name__ == "__main__":
    main()
