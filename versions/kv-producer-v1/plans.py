"""Select sites solely from the original-concept ranks of the archived pair bank."""

import torch

GRID = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0)
FROZEN = "1cae30d5ed18896c3548f56163f28c224475f4fda86a8202e47b90992d8165b7"
SCOPES = ("local", "all")
CONTROLS = ("hit", "miss", "random", "orthogonal")
NATIVE = [
    "clean",
    "vanilla",
    "producer_local",
    "producer_all",
    "producer_current_local",
    "producer_current_all",
    "producer_joint_local",
    "producer_joint_all",
    "output_local",
    "output_all",
    "output_joint_local",
    "output_joint_all",
    "producer_zero",
    "producer_current_zero",
    "producer_joint_zero",
    "both_zero",
    "residual_zero",
    "vanilla_zero",
]
ROWS = NATIVE


# Edit the earlier block input that produced the selected key and value. Include
# position-zero controls.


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

    return dict(
        hits=hits,
        current=sorted(h[0]),
        edges=sorted(h[1]),
        producer_sites=sorted((j - 1, p) for j, p in h[1]),
    )


def masks(plan, T):
    H = torch.zeros(63, len(ROWS), T, dtype=torch.bool)
    E = torch.zeros(63, len(ROWS), T, T, dtype=torch.bool)
    H[8:63:8, 1, 1:] = True
    H[8:63:8, -1, :] = True
    for r, name in enumerate(ROWS[2:-1], 2):
        family, scope = name.rsplit("_", 1)
        start = {"local": T - 1, "all": 1, "zero": 0}[scope]
        if family not in ("producer", "output"):
            H[plan["current"], r, start:] = True
        for j, p in plan["edges"]:
            # Block j consumes the residual produced by block j-1. Intervene
            # upstream of both K and V, then recompute the whole network.
            if family != "both":
                layer = j - 1 if family.startswith("producer") else j
                if scope == "local":
                    H[layer, r, p] = True
                else:
                    H[layer, r, start:] = True
            if family.endswith("joint") or family == "both":
                E[j, r, T - 1 if scope == "local" else p :, p] = True
    assert not H[:, 0].any() and not E[:, 0].any() and not E.triu(1).any()
    return H, E
