"""Select sites solely from the original-concept ranks of the archived pair bank."""

import random
import torch

GRID = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0)
FROZEN = "1cae30d5ed18896c3548f56163f28c224475f4fda86a8202e47b90992d8165b7"
SCOPES = ("local", "all")
CONTROLS = ("hit", "miss", "random", "orthogonal")
NATIVE = [
    "clean",
    "vanilla",
    "both_local",
    "both_all",
    "current_local",
    "current_all",
    "attention_local",
    "attention_all",
    "residual_local",
    "residual_all",
]
ROWS = NATIVE + [f"matched_{kind}_{scope}" for scope in SCOPES for kind in CONTROLS]


# Build edits from all pairs that recover the supplied concept. Compare individual sites
# with whole-layer edits.


def select(d):
    T = len(d["tokens"])
    bank = d["selected"]
    pairs = bank["pair_coords"]
    ranks = bank["pair_ranks"]
    assert len(pairs) == len(ranks) == len(set(map(tuple, pairs))) == 1000
    assert d["sha256"] == FROZEN
    h, miss = (set(), set()), (set(), set())
    hits = []
    for k, ((i, j, lag), rank) in enumerate(zip(pairs, ranks)):
        assert 0 <= i < 63 and j in range(3, 63, 4) and 1 <= lag < T and rank > 0
        I, E = h if rank <= 10 else miss
        I.add(i)
        E.add((j, T - 1 - lag))
        if rank <= 10:
            hits.append(k)
    assert hits
    # Disjoint failure controls. Match edge counts separately at each source
    # position so that query expansion also covers the same number of edges.
    rng = random.Random(2026121300 + d["index"])
    arms = {k: [[], []] for k in CONTROLS}

    def allocate(left, right, part):
        exclusive = right - left
        n = min(len(left), len(exclusive))
        for k, pool in [("hit", left), ("miss", exclusive), ("random", left | right)]:
            arms[k][part].extend(rng.sample(sorted(pool), n))

    allocate(h[0], miss[0], 0)
    for p in range(T - 1):
        allocate(*[{a for a in x[1] if a[1] == p} for x in (h, miss)], 1)
    arms["orthogonal"] = arms["hit"]
    assert all(arms["hit"]) and not (
        set(arms["miss"][0]) & h[0] or set(arms["miss"][1]) & h[1]
    )
    return dict(hits=hits, current=sorted(h[0]), edges=sorted(h[1]), controls=arms)


def masks(plan, T):
    # H indexes block outputs. E indexes attention writes (layer,query,key).
    H = torch.zeros(63, len(ROWS), T, dtype=torch.bool)
    E = torch.zeros(63, len(ROWS), T, T, dtype=torch.bool)
    H[8:63:8, 1, 1:] = True
    for r, name in enumerate(ROWS[2:], 2):
        family, scope = name.rsplit("_", 1)
        dense = scope == "all"
        matched = family.startswith("matched_")
        if matched:
            I, edges = plan["controls"][family.split("_")[1]]
        else:
            I, edges = plan["current"], plan["edges"]
        if family != "attention":
            H[I, r, 1 if dense else T - 1 :] = True
        for j, p in edges:
            if family == "residual":
                # Alternative using the earlier token's block output in place of its write.
                if dense:
                    H[j, r, 1:] = True
                else:
                    H[j, r, p] = True
            elif family != "current":
                E[j, r, p if dense else T - 1 :, p] = True
    assert not H[:, 0].any() and not E[:, 0].any() and not E.triu(1).any()
    for scope in SCOPES:
        idx = [ROWS.index(f"matched_{kind}_{scope}") for kind in CONTROLS]
        for mat in (H, E):
            sizes = mat[:, idx].sum(0)
            assert (sizes == sizes[:1]).all()
    return H, E
