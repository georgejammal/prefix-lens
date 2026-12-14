"""Label-blind Qwen readout families. A site ID encodes lag * 63 + layer."""

from itertools import combinations
from random import Random

import numpy as np

L = 63
SEEDS = tuple(range(8, 57, 8))
WINDOWS = (2, 3, 5, 8)
SIZES = (2, 3, 4, 5, 6, "mixed")
CAPS = (10, 30, 50, 100)
SELECTORS = ("uniform", "coverage", "diversity")
FAMILIES = ("single", "layer", "time", "joint")
ALLOC = {"balanced200": (56, 48, 48, 48), "singles250": (100, 50, 50, 50)}
SEED = 121127


# Enumerate single states and spatial, temporal and joint mixtures. Compare
# representation diversity and vocabulary coverage at controlled budgets.


def draw(kind, k, window, rng):
    """Sample uniformly without replacement within a family, clipping finite banks."""
    if kind == "single":
        sites = [i for i in range((window + 1) * L) if i not in SEEDS]
        rng.shuffle(sites)
        return [(i,) for i in sites[:193]]
    if kind == "time":
        lags = list(combinations(range(window + 1), k))
        n = len(lags) * L
        return [
            tuple(t * L + ix % L for t in lags[ix // L])
            for ix in rng.sample(range(n), min(n, 193))
        ]
    result = {}
    while len(result) < 193:
        if kind == "layer":
            lag = rng.randrange(window + 1)
            sites = tuple(sorted(lag * L + l for l in rng.sample(range(L), k)))
        else:
            sites = tuple(sorted(rng.sample(range((window + 1) * L), k)))
            if sites[0] // L == sites[-1] // L or len({s % L for s in sites}) == 1:
                continue
        result[sites] = None
    return list(result)


def interleave(groups, seed):
    """One row per available size per round, with a reproducible remainder."""
    order = list(groups)
    Random(seed).shuffle(order)
    result = []
    for i in range(193):
        for k in order:
            if i < len(groups[k]):
                result.append(groups[k][i])
        if len(result) >= 193:
            break
    return result[:193]


def plan(index, length):
    """Return a single bank of unique recipes and 271 views on that bank."""
    assert length >= 6
    seed = SEED + index * 100000
    bank, family, pools, names = {}, [], [], []

    def add(recipes, kind):
        out = []
        for r in recipes:
            if r not in bank:
                bank[r] = len(bank)
                family.append(FAMILIES.index(kind))
            out.append(bank[r])
        return out

    anchors = add([(i,) for i in SEEDS], "single")

    def emit(arm, j, k, omitted, rest):
        ids = anchors + rest
        assert len(ids) == len(set(ids)) and 7 <= len(ids) <= 250
        names.append((arm, j, str(k), omitted))
        pools.append(ids)

    for j in WINDOWS:
        w = min(j, length - 1)
        base = seed + 1000 * w
        singles = add(draw("single", 1, w, Random(base)), "single")
        emit("single", j, 1, "none", singles)
        blocks = {}
        for f, kind in enumerate(FAMILIES[1:], 1):
            groups = {
                k: add(draw(kind, k, w, Random(base + 100 * f + k)), kind)
                for k in SIZES[:-1]
            }
            groups["mixed"] = interleave(groups, base + 100 * f + 11)
            blocks[kind] = groups
            for k in SIZES:
                if groups[k]:
                    emit(kind, j, k, "none", groups[k])
        for k in SIZES:
            for arm, budgets in ALLOC.items():
                parts = [singles[: budgets[0] - 7]]
                parts.extend(
                    blocks[kind][k][:limit]
                    for kind, limit in zip(FAMILIES[1:], budgets[1:])
                )
                # A removal drops only its own proposals, never the seven anchors.
                for omitted in ("none", *FAMILIES) if all(parts) else ("none",):
                    emit(
                        arm,
                        j,
                        k,
                        omitted,
                        [
                            v
                            for kind, chunk in zip(FAMILIES, parts)
                            if kind != omitted
                            for v in chunk
                        ],
                    )
    assert len(pools) == len(set(names)) == 271
    recipes = np.full((len(bank), 6), -1, np.int16)
    for r, ix in bank.items():
        recipes[ix, : len(r)] = r
    pool = np.full((len(pools), 250), -1, np.int32)
    for i, ids in enumerate(pools):
        pool[i, : len(ids)] = ids
    return names, recipes, np.asarray(family, np.uint8), pool


def selectors(pool, top10, similarities, priority):
    """Select from one pool. Return global IDs, never labels or ranks.

    Priority is a shared random permutation of the recipe bank. Restricting it
    to a subpool couples random controls and tie breaks across ablations.
    """
    ids = pool[pool >= 0]
    after = ids[7:]
    ids = np.concatenate((ids[:7], after[priority[after].argsort()]))
    n = len(ids)
    limit = min(100, n)
    out = np.full((3, 100), -1, np.int32)
    out[0, :limit] = ids[:limit]
    out[:, :7] = ids[:7]
    # Reindex local similarity matrix from original to randomized pool order.
    perm = np.concatenate((np.arange(7), 7 + priority[after].argsort()))
    sim = similarities[perm[:, None], perm]
    nearest = sim[:, :7].max(1)
    nearest[:7] = np.inf
    # Token-to-row inverted index makes each token's coverage cost payable once.
    words = top10[ids]
    flat = words.ravel()
    _, inv = np.unique(flat, return_inverse=True)
    inv = inv.reshape(-1)
    ix = inv.argsort(kind="stable")
    start = np.r_[0, np.cumsum(np.bincount(inv))]
    row = ix // 10
    seen = np.zeros(len(start) - 1, bool)
    reward = np.full(n, 10, dtype=np.int16)
    for t in range(limit):
        if t >= 7:
            pick = nearest.argmin()
            out[2, t] = ids[pick]
            np.maximum(nearest, sim[pick], out=nearest)
            nearest[pick] = np.inf
        pick = t if t < 7 else reward.argmax()
        out[1, t] = ids[pick]
        reward[pick] = -1000
        for token in inv[pick * 10 : (pick + 1) * 10]:
            if not seen[token]:
                seen[token] = True
                reward[row[start[token] : start[token + 1]]] -= 1
    return out
