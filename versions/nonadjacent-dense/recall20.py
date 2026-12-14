"""Replay the archived non-adjacent grids with ranks retained through 20."""

import argparse
import json
import os
from fractions import Fraction

import numpy as np
import pandas as pd
import torch

from dense_nonadjacent import (
    ROOT,
    make_olmo_ranker,
    make_qwen_ranker,
    olmo_inputs,
    qwen_inputs,
    recall,
)
from od_grid import store


def historical_grid(model, method, dense, edges):
    """Return original fractions, capped ranks, and per-grid fraction selections."""
    if dense:
        base = ROOT / "results/nonadjacent-dense-v1" / model / f"N{dense:04d}"
        summary = json.loads((base / "summary.json").read_text())
        assert method == ("J++" if model == "qwen" else "Logit")
        assert summary["blends_per_pair"] == dense
        assert summary["nonadjacent_pairs"] == [list(edge) for edge in edges]
        points = [Fraction(j, dense + 1) for j in range(1, dense + 1)]

        def reference(a, b):
            with np.load(base / f"pair-{a:02d}-{b:02d}.npz") as old:
                assert (
                    tuple(old["edge"]) == (a, b)
                    and int(old["denominator"]) == dense + 1
                )
                return old["ranks"]

        return points, {dense: np.arange(dense)}, reference

    if model == "qwen":
        with np.load(ROOT / "results/depth-grid" / f"{method}.npz") as old:
            rows = old["points"]
            ranks = old["ranks"]
        points = [Fraction(j, 6) for j in range(1, 6)]
        counts = [1, 2, 5]

        def reference(a, b):
            match = (
                (rows[:, 0] == "shuffled")
                & (rows[:, 1] == str(a))
                & (rows[:, 2] == str(b))
            )
            assert np.array_equal(rows[match, 3].astype(int), np.arange(1, 6))
            return ranks[match]
    else:
        base = ROOT / "results/olmo-depth-grid-v1" / method
        summary = json.loads((base / "summary.json").read_text())
        counts = [int(n) for n in summary["grid_denominators"]]
        points = sorted({Fraction(j, n + 1) for n in counts for j in range(1, n + 1)})

        def reference(a, b):
            with np.load(base / f"nonadjacent-{a:02d}-{b:02d}.npz") as old:
                assert [Fraction(int(n), int(d)) for n, d in old["fractions"]] == points
                return old["ranks"]

    lookup = {fraction: i for i, fraction in enumerate(points)}
    selections = {
        n: [lookup[Fraction(j, n + 1)] for j in range(1, n + 1)] for n in counts
    }
    return points, selections, reference


@torch.inference_mode()
def run(model, method, dense):
    olmo = model == "olmo"
    h, keys, labels, decode, meta, edges, old_real, _, ref_targets = (
        olmo_inputs(method) if olmo else qwen_inputs(method)
    )
    rows = [
        (i, *key, word, tokens)
        for i, (key, group) in enumerate(zip(keys, labels, strict=True))
        for word, tokens in group.items()
    ]
    frame = pd.DataFrame(
        [row[1:4] for row in rows], columns=["task", "item", "intermediate"]
    )
    assert (
        np.array_equal(frame.to_numpy(), ref_targets) and not frame.duplicated().any()
    )
    assert (len(keys), len(rows), len(edges)) == (
        (227, 286, 30) if olmo else (329, 526, 62)
    )
    owners = torch.tensor([row[0] for row in rows], device=h.device)
    width = max(len(row[4]) for row in rows)
    ids = torch.tensor(
        [row[4] + [row[4][0]] * (width - len(row[4])) for row in rows], device=h.device
    )
    excluded = torch.tensor(meta["excluded"], device=h.device)
    rank = (
        make_olmo_ranker(decode, excluded, owners, ids, cutoff=20)
        if olmo
        else make_qwen_ranker(decode, excluded, owners, ids, len(keys), cutoff=20)
    )
    destination = (
        ROOT
        / "results/nonadjacent-r20"
        / model
        / method
        / (f"N{dense:04d}" if dense else "original")
    )
    destination.mkdir(parents=True, exist_ok=True)
    points, grids, reference = historical_grid(model, method, dense, edges)
    step = 1 if olmo else 6
    real = np.concatenate([rank(h[i : i + step]) for i in range(0, len(h), step)])
    assert real.shape == old_real.shape and 1 <= real.min() <= real.max() <= 21
    best = {n: real.min(axis=0).copy() for n in [0, *grids]}
    old_best = {n: old_real.min(axis=0).copy() for n in best}
    fractions = np.array([(f.numerator, f.denominator) for f in points])
    print(f"{model} {method} {list(grids)}: scored {len(real)} real layers", flush=True)
    for a, b in edges:
        cache = destination / f"pair-{a:02d}-{b:02d}.npz"
        if not cache.is_file():
            chunks = []
            for i in range(0, len(points), step):
                weights = [float(f) for f in points[i : i + step]]
                if olmo:
                    states = torch.lerp(h[a], h[b], weights[0])[None]
                else:
                    w = torch.tensor(weights, device=h.device, dtype=h.dtype)[
                        :, None, None
                    ]
                    states = torch.lerp(h[a][None], h[b][None], w)
                chunks.append(rank(states))
            store(cache, ranks=np.concatenate(chunks), fractions=fractions)
        with np.load(cache) as saved:
            assert np.array_equal(fractions, saved["fractions"])
            ranks = saved["ranks"]
        prior = reference(a, b)
        assert ranks.shape == prior.shape == (len(points), len(rows))
        assert 1 <= ranks.min() <= ranks.max() <= 21
        for n, selected in grids.items():
            best[n] = np.minimum(best[n], ranks[selected].min(axis=0))
            old_best[n] = np.minimum(old_best[n], prior[selected].min(axis=0))
        print(f"finished pair {a} {b}", flush=True)
    out = {}
    for n in best:
        counts = {
            k: int(np.count_nonzero((best[n] <= k) != (old_best[n] <= k)))
            for k in (5, 10)
        }
        out[n] = dict(
            points_per_pair=n,
            positions=len(real) + n * len(edges),
            scores=recall(best[n], frame, cutoffs=(5, 10, 20)),
            target_hit_disagreements_with_archive=counts,
        )
    frame.assign(**{f"best_rank_capped_21_N{n}": v for n, v in best.items()}).to_csv(
        destination / "targets.csv", index=False
    )
    result = dict(
        model=meta["model"],
        lens=method,
        items=len(keys),
        targets=len(rows),
        real_layers=len(real),
        nonadjacent_pairs=edges,
        results=out,
    )
    tmp = destination / "summary.tmp"
    tmp.write_text(json.dumps(result, indent=2))
    tmp.replace(destination / "summary.json")
    print(
        {
            n: (
                val["scores"][20]["macro"],
                val["target_hit_disagreements_with_archive"],
            )
            for n, val in out.items()
        },
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=("qwen", "olmo"))
    parser.add_argument("method", nargs="?", choices=("J++", "Logit", "Tuned"))
    parser.add_argument("dense", type=int, nargs="?", default=0)
    args = parser.parse_args()
    if args.method is None:
        tasks = (
            [
                ("J++", 1000),
                ("J++", 0),
                ("Logit", 0),
                ("Tuned", 0),
                ("J++", 100),
                ("J++", 200),
            ]
            if args.model == "qwen"
            else [("Logit", 1000), ("J++", 0), ("Tuned", 0), ("Logit", 0)]
        )
        method, dense = tasks[int(os.environ["SLURM_ARRAY_TASK_ID"])]
    else:
        method, dense = args.method, args.dense
    run(args.model, method, dense)
