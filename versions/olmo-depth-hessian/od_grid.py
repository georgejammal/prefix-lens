"""Compare equally sized adjacent and shuffled interpolation grids in final-layer space."""

import json
import os
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from ha_score import rank_batch
from od_common import (
    DATA,
    DEPTH,
    LAYERS,
    PAPER,
    ROOT,
    TAG,
    cohort,
    decoder,
    matrices,
    load,
)

COUNTS = (1, 5, 100)
LOGIT_COUNTS = (1, 5, 10, 50, 100, 200)
METHODS = ("J++", "Logit", "Tuned")


def grids():
    rng = np.random.default_rng(0)
    order = np.asarray(LAYERS)
    while True:
        order[1:-1] = rng.permutation(LAYERS[1:-1])
        if (np.abs(np.diff(order)) > 1).all():
            break
    return {
        "adjacent": list(zip(LAYERS, LAYERS[1:])),
        "nonadjacent": [(int(a), int(b)) for a, b in zip(order, order[1:])],
    }


def store(path, **arrays):
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def grid_points(counts):
    return {n: [Fraction(i, n + 1) for i in range(1, n + 1)] for n in counts}


def edge_ranks(cache, points, n_targets, evaluate):
    saved = {}
    if cache.exists():
        with np.load(cache, allow_pickle=False) as data:
            if "fractions" in data:
                prior = [Fraction(int(a), int(b)) for a, b in data["fractions"]]
            else:
                prior = sorted(set().union(*grid_points(COUNTS).values()))
            ranks = data["ranks"]
        if len(set(prior)) != len(prior) or ranks.shape != (len(prior), n_targets):
            raise ValueError(
                f"Unexpected rank dimensions or duplicate fractions in {cache}"
            )
        saved = dict(zip(prior, ranks, strict=True))
    missing = [point for point in points if point not in saved]
    for point in missing:
        saved[point] = evaluate(point)
    result = np.stack([saved[point] for point in points])
    if missing:
        fractions = np.asarray([(p.numerator, p.denominator) for p in points])
        store(cache, ranks=result, fractions=fractions)
    return result


def make_vectors(method):
    weights = matrices() if method == "J++" else None
    saved = load(ROOT / "artifacts" / TAG / "tuned.pt") if method == "Tuned" else None
    vectors = []
    for l in LAYERS:
        states, keys, labels, _ = cohort(l, ("eval",))
        h = states[:, 0].cuda()
        if method == "J++":
            h = h @ weights[l].cuda().float().T
        elif method == "Tuned":
            pars = saved[l] if l in PAPER else load(DATA / f"tuned-{l:02d}.pt")["state"]
            h = h + F.linear(h, pars["weight"].cuda(), pars["bias"].cuda())
        vectors.append(h)
    return torch.stack(vectors), keys, labels


@torch.no_grad()
def run(method):
    path = DEPTH / method
    path.mkdir(parents=True, exist_ok=True)
    h, keys, labels = make_vectors(method)
    rows = [
        (i, task, item, label, ids)
        for i, ((_, task, item), group) in enumerate(zip(keys, labels, strict=True))
        for label, ids in group.items()
    ]
    pairs = pd.DataFrame(
        [r[1:4] for r in rows], columns=["task", "item", "intermediate"]
    )
    assert len(pairs) == 286 and len(keys) == 227
    pairs.to_csv(path / "targets.csv", index=False)
    ix = pd.MultiIndex.from_frame(pairs)
    maxwidth = max(len(r[4]) for r in rows)
    owner = torch.tensor([r[0] for r in rows], device="cuda")
    targets = torch.tensor(
        [r[4] + [r[4][0]] * (maxwidth - len(r[4])) for r in rows], device="cuda"
    )
    decode, meta = decoder()
    excluded = torch.tensor(meta["excluded"], device="cuda")

    def rank(states):
        return rank_batch(decode, states, excluded, owner, targets)

    real = np.stack([rank(v) for v in h])
    store(path / "real.npz", ranks=real)
    cmp = {"Logit": "logit", "Tuned": "Tuned", "J++": "Jpp"}[method]
    old = pd.read_csv(
        ROOT / "results/R6" / TAG / "held-out-ranks.csv.gz", keep_default_na=False
    ).rename(columns={"eval": "task"})
    tab = (
        old[old.lens == cmp]
        .pivot(index=list(pairs.columns), columns="layer", values="rank")
        .reindex(ix)[PAPER]
    )
    assert tab.notna().all().all()
    agreement = {
        str(k): float(((real[PAPER] <= k) == (tab.to_numpy().T <= k)).mean())
        for k in (5, 10)
    }
    if min(agreement.values()) < 0.99:
        raise ValueError(
            f"{method} original seven-layer controls disagree: {agreement}"
        )

    counts = LOGIT_COUNTS if method == "Logit" else COUNTS
    fractions = grid_points(counts)
    points = sorted(set().union(*fractions.values()))
    point_index = {f: i for i, f in enumerate(points)}
    indices = {n: [point_index[f] for f in fs] for n, fs in fractions.items()}
    pairs_by_mode = grids()
    best = {"seven": real[PAPER].min(0), "all": real.min(0)}
    for mode, edges in pairs_by_mode.items():
        assert len(edges) == 30
        for n in counts:
            best[f"{mode}-{n}"] = best["all"].copy()
        for left, right in edges:
            cache = path / f"{mode}-{left:02d}-{right:02d}.npz"
            ranks = edge_ranks(
                cache,
                points,
                len(pairs),
                lambda f: rank(torch.lerp(h[left], h[right], float(f))),
            )
            for n in counts:
                label = f"{mode}-{n}"
                best[label] = np.minimum(best[label], ranks[indices[n]].min(0))
        print("scored", method, mode, flush=True)
    summary = {}
    for scheme, ranks in best.items():
        summary[scheme] = {}
        for k in (5, 10):
            item = (
                pd.Series(ranks <= k, index=ix).groupby(level=["task", "item"]).mean()
            )
            scores = item.groupby(level="task").mean() * 100
            summary[scheme][k] = {
                "macro": float(scores.mean()),
                "per_task": scores.to_dict(),
                "hits": int((ranks <= k).sum()),
            }
    output = dict(
        model=meta["model"],
        items=len(keys),
        targets=len(pairs),
        method=method,
        results=summary,
        pairs=pairs_by_mode,
        seed=0,
        grid_denominators={n: n + 1 for n in counts},
        seven_layer_agreement=agreement,
    )
    tmp = path / "summary.tmp"
    tmp.write_text(json.dumps(output, indent=2))
    tmp.replace(path / "summary.json")
    print(method, {s: v[10]["macro"] for s, v in summary.items()}, flush=True)


if __name__ == "__main__":
    import sys

    run(
        METHODS[int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))]
        if len(sys.argv) == 1
        else sys.argv[1]
    )
