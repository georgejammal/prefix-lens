"""Rank unique earlier sites by the best source rank of any supporting pair."""

import random
import torch

GRID = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)
BUDGETS = (5, 10, 20, 50)
FROZEN = "1cae30d5ed18896c3548f56163f28c224475f4fda86a8202e47b90992d8165b7"
FAMILIES = ("output", "producer", "random_output", "random_producer")
NATIVE = ["clean", "vanilla"] + [f"{kind}_{b}" for b in BUDGETS for kind in FAMILIES]
ROWS = NATIVE


# Rank qualifying earlier inputs and cap the number of distinct sites per prompt. Compare
# matched random sets.


def select(d):
    t = len(d["tokens"]) - 1
    # Several readouts can lead to the same intervention. A site is a unique
    # layer and absolute token position, regardless of how many pairs found it.
    bank = d["selected"]
    pairs = bank["pair_coords"]
    ranks = bank["pair_ranks"]
    assert len(pairs) == len(ranks) == len(set(map(tuple, pairs))) == 1000
    assert d["sha256"] == FROZEN
    hits = []
    currents = set()
    best = {}
    pool = set()
    for index, ((i, j, lag), r) in enumerate(zip(pairs, ranks)):
        assert 0 <= i < 63 and j in range(3, 63, 4) and 1 <= lag <= t and r > 0
        site = (j, t - lag)
        pool.add(site)
        if r <= 10:
            hits.append(index)
            currents.add(i)
            # Resolve ties by first occurrence in the original random draw.
            best[site] = min(best.get(site, (11, 1000)), (r, index))
    assert hits
    ordered = sorted(best, key=best.get)
    # Sample from distinct archived earlier sites without consulting ranks.
    # Both layer choices share the same random order and the same count.
    control = sorted(pool)
    random.Random(26513 + d["index"]).shuffle(control)
    return dict(
        hits=hits,
        current=sorted(currents),
        edges=ordered,
        rank_and_first_pair=[best[site] for site in ordered],
        random_edges=control[: min(max(BUDGETS), len(ordered))],
        pool_size=len(pool),
    )


def masks(plan, T):
    H = torch.zeros(63, len(ROWS), T, dtype=torch.bool)
    E = torch.zeros(63, len(ROWS), T, T, dtype=torch.bool)
    H[8:63:8, 1, 1:] = True
    for r, name in enumerate(ROWS[2:], 2):
        kind, b = name.rsplit("_", 1)
        sites = plan["random_edges" if kind.startswith("random_") else "edges"]
        for j, p in sites[: int(b)]:
            assert 0 <= p < T - 1
            H[j - int(kind.endswith("producer")), r, p] = True
        assert H[:, r].sum() == min(int(b), len(plan["edges"]))
    return H, E
