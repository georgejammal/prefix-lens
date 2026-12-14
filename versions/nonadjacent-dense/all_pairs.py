"""Score J++ on uniform interior grids for non-adjacent layer pairs."""

import argparse
import hashlib
import json
from fractions import Fraction
from itertools import combinations

import numpy as np
import pandas as pd
import torch

from dense_nonadjacent import (
    ROOT,
    make_olmo_ranker,
    make_qwen_ranker,
    olmo_inputs,
    qwen_inputs,
)
from od_grid import store

KEYS = ["task", "item", "intermediate"]


# Scan fixed layer gaps and then every nonadjacent pair. Keep cutoffs and numbers of
# points per pair separate.


@torch.inference_mode()
def score(model, points=5):
    olmo = model == "olmo"
    h, keys, labels, decode, meta, path, _, _, target_order = (
        olmo_inputs("J++") if olmo else qwen_inputs("J++")
    )
    archive = ROOT / "results/nonadjacent-r20" / model / "J++" / "original"
    run_dir = (
        "nonadjacent-all-pairs-v1"
        if points == 5
        else f"nonadjacent-all-pairs-n{points}-v1"
    )
    dest = ROOT / "results" / run_dir / model
    dest.mkdir(parents=True, exist_ok=True)
    targets = pd.read_csv(archive / "targets.csv", dtype=str, keep_default_na=False)
    rows = [
        (i, *key, word, ids)
        for i, (key, group) in enumerate(zip(keys, labels, strict=True))
        for word, ids in group.items()
    ]
    assert np.array_equal(targets[KEYS].to_numpy(), target_order)
    assert np.array_equal(target_order, [row[1:4] for row in rows])
    assert not targets.duplicated(KEYS).any()
    n_layers = len(h)
    old_edges = {tuple(sorted(edge)) for edge in path}
    all_edges = [(a, b) for a, b in combinations(range(n_layers), 2) if b - a >= 2]
    new_edges = [edge for edge in all_edges if edge not in old_edges]
    assert len(old_edges) == len(path) == n_layers - 1
    assert old_edges <= set(all_edges)
    assert (len(keys), len(rows), len(new_edges)) == (
        (227, 286, 405) if olmo else (329, 526, 1829)
    )
    source_hash = hashlib.sha256((archive / "targets.csv").read_bytes()).hexdigest()

    width = max(len(row[4]) for row in rows)
    ids = torch.tensor(
        [row[4] + [row[4][0]] * (width - len(row[4])) for row in rows], device=h.device
    )
    owners = torch.tensor([row[0] for row in rows], device=h.device)
    excluded = torch.tensor(meta["excluded"], device=h.device)
    rank = (
        make_olmo_ranker(decode, excluded, owners, ids, cutoff=20)
        if olmo
        else make_qwen_ranker(decode, excluded, owners, ids, len(keys), cutoff=20)
    )

    def weights_for(n):
        return [float(Fraction(j, n + 1)) for j in range(1, n + 1)]

    def score_edge(a, b, weights):
        if olmo:
            return np.concatenate(
                [rank(torch.lerp(h[a], h[b], f)[None]) for f in weights]
            )
        parts = []
        for i in range(0, len(weights), 5):
            w = torch.tensor(weights[i : i + 5], device=h.device, dtype=h.dtype)[
                :, None, None
            ]
            parts.append(rank(torch.lerp(h[a][None], h[b][None], w)))
        return np.concatenate(parts)

    step = 1 if olmo else 6
    real = np.concatenate(
        [rank(h[i : i + step]) for i in range(0, n_layers, step)]
    ).min(0)
    path_best = real.copy()
    for a, b in path:
        path_best = np.minimum(path_best, score_edge(a, b, weights_for(5)).min(0))
    controls = {}
    for n, observed in [(0, real), (5, path_best)]:
        expected = targets[f"best_rank_capped_21_N{n}"].to_numpy(dtype=int)
        controls[n] = {
            k: int(np.count_nonzero((expected <= k) != (observed <= k)))
            for k in (5, 10, 20)
        }
    print("Historical target hit disagreements", controls, flush=True)
    if any(count for v in controls.values() for count in v.values()):
        raise ValueError(f"Historical benchmarks did not replay: {controls}")
    planned = new_edges if points == 5 else all_edges
    weights = weights_for(points)
    for i in range(0, len(planned), 32):
        edges = planned[i : i + 32]
        file = dest / f"group-{i:04d}.npz"
        if not file.exists():
            ranks = np.stack([score_edge(a, b, weights) for a, b in edges])
            assert ranks.dtype == np.uint8 and 1 <= ranks.min() <= ranks.max() <= 21
            store(
                file,
                edges=np.asarray(edges),
                ranks=ranks,
                anchor_sha256=np.asarray(source_hash),
            )
        with np.load(file, allow_pickle=False) as z:
            assert (
                np.array_equal(z["edges"], edges)
                and z["anchor_sha256"].item() == source_hash
            )
            assert z["ranks"].shape == (len(edges), points, len(targets))
        if i % 256 == 0 or i + 32 >= len(planned):
            print(
                "Completed",
                min(i + 32, len(planned)),
                "of",
                len(planned),
                "pairs",
                flush=True,
            )
    manifest = dict(
        model=meta["model"],
        layers=n_layers,
        items=len(keys),
        targets=len(rows),
        path=path,
        new_pairs=len(new_edges),
        scored_pairs=len(planned),
        fractions=[[i, points + 1] for i in range(1, points + 1)],
        anchor_sha256=source_hash,
        replay_disagreements=controls,
    )
    tmp = dest / "completed.tmp"
    tmp.write_text(json.dumps(manifest, indent=2))
    tmp.replace(dest / "completed.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["qwen", "olmo"])
    parser.add_argument("--points", type=int, choices=[5, 10, 50, 200], default=5)
    args = parser.parse_args()
    score(args.model, args.points)
