"""Target-blind candidate construction and selection. Sites are lag * 63 + layer."""

from itertools import combinations
from random import Random

import numpy as np
import torch
from torch.nn import functional as F

LAYERS = 63
ANCHORS = (8, 16, 24, 32, 40, 48, 56)
READOUTS = 100
BUDGETS = (200, 1000, 10000)
METHODS = ("attention_current", "attention_all_queries", "farthest_first", "uniform")


# Select at most 100 candidates from a wider hidden-state pool using attention and
# farthest-first selection.


def candidate_bank(positions, seed, capacity=10000):
    """Nested round-robin sample of unique singles, layer pairs, time pairs, and joint pairs."""
    depths = list(combinations(range(LAYERS), 2))
    times = list(combinations(range(positions), 2))
    singles = [i for i in range(positions * LAYERS) if i not in ANCHORS]
    sizes = (
        len(singles),
        positions * len(depths),
        len(times) * LAYERS,
        len(times) * LAYERS * (LAYERS - 1),
    )
    order = []
    counts = [0] * 4
    while len(order) < min(capacity, sum(sizes) + len(ANCHORS)) - len(ANCHORS):
        for k in range(4):
            if counts[k] < sizes[k] and len(order) < capacity - len(ANCHORS):
                order.append(k)
                counts[k] += 1
    draws = [
        iter(Random(seed + k).sample(range(n), count))
        for k, (n, count) in enumerate(zip(sizes, counts))
    ]
    out = [(l, -1) for l in ANCHORS]
    for kind in order:
        ix = next(draws[kind])
        if kind == 0:
            row = (singles[ix], -1)
        elif kind == 1:
            lag, pair = divmod(ix, len(depths))
            l, m = depths[pair]
            row = (lag * LAYERS + l, lag * LAYERS + m)
        elif kind == 2:
            pair, l = divmod(ix, LAYERS)
            u, v = times[pair]
            row = (u * LAYERS + l, v * LAYERS + l)
        else:
            pair, rem = divmod(ix, LAYERS * (LAYERS - 1))
            l, m = divmod(rem, LAYERS - 1)
            u, v = times[pair]
            row = (u * LAYERS + l, v * LAYERS + m + int(m >= l))
        out.append(row)
    return np.asarray(out, dtype=np.int32)


def site_scores(graph, blocks):
    """Percentile-rank key positions per attention block. Match to the nearest input depth."""
    graph = np.asarray(graph, dtype=np.float32)
    layers, t, end = graph.shape
    assert t == end and layers == len(blocks) and t >= 2 and np.isfinite(graph).all()
    if np.triu(graph, 1).max() > 1e-5 or not np.allclose(graph.sum(-1), 1, atol=0.015):
        raise ValueError("Expected causal, row-normalized attention probabilities")
    current = graph[:, -1]
    # For a past key p, count only queries q > p through the designated readout.
    # For the current key the current query provides the only observation.
    later = np.tril(graph, -1).sum(axis=1) / np.maximum(t - 1 - np.arange(t), 1)
    later[:, -1] = current[:, -1]
    mapped = np.abs(np.arange(LAYERS)[:, None] - (np.asarray(blocks) - 1)).argmin(1)

    def percentiles(a):
        less = (a[:, :, None] > a[:, None, :]).sum(-1)
        tied = (a[:, :, None] == a[:, None, :]).sum(-1)
        return ((less + (tied - 1) / 2) / (t - 1))[mapped, ::-1].T.flatten()

    return percentiles(current), percentiles(later)


def candidate_scores(sites, bank):
    first, second = bank.T
    return np.where(
        second < 0, sites[first], (sites[first] + sites[second.clip(min=0)]) / 2
    )


def make_vectors(z, bank):
    ids = torch.as_tensor(bank, device=z.device, dtype=torch.long)
    scaled = z * torch.rsqrt(z.square().mean(1, keepdim=True) + 1e-12)
    out = z[ids[:, 0]]
    pairs = ids[:, 1] >= 0
    a, b = ids[pairs].T
    out[pairs] = (scaled[a] + scaled[b]) * 0.5
    return out


def farthest(unit, priority):
    """Maintain one nearest-selected similarity per candidate. No vocabulary scores."""
    n = len(unit)
    fixed = len(ANCHORS)
    # Break exact cosine ties in a deterministic shuffled order.
    order = np.r_[np.arange(fixed), fixed + np.argsort(priority[fixed:])]
    order = torch.as_tensor(order, device=unit.device)
    x = unit.index_select(0, order)
    closest = (x @ x[:fixed].T).amax(1)
    closest[:fixed] = torch.inf
    picked = [order[:fixed]]
    for _ in range(min(READOUTS, n) - fixed):
        best = closest.argmin().view(1)
        picked.append(order.index_select(0, best))
        sim = torch.mv(x, x.index_select(0, best).squeeze(0))
        closest = torch.maximum(closest, sim)
        closest.index_fill_(0, best, torch.inf)
    return torch.cat(picked).cpu().numpy()


def selections(vectors, bank, site, budgets, seed):
    """Freeze each selection before any vocabulary-head evaluation."""
    unit = F.normalize(vectors, dim=1)
    priority = np.random.default_rng(seed).permutation(len(bank))
    scores = [candidate_scores(s, bank) for s in site]
    picks = {}
    for cap in budgets:
        assert READOUTS <= cap <= len(bank)
        fixed = len(ANCHORS)
        tail = np.arange(fixed, cap)
        idx = [tail[np.lexsort((priority[tail], -values[tail]))] for values in scores]
        idx.append(tail[np.argsort(priority[tail])])
        for name, selected in zip((METHODS[0], METHODS[1], METHODS[3]), idx):
            picks[name, cap] = np.r_[np.arange(fixed), selected[: READOUTS - fixed]]
        picks[METHODS[2], cap] = farthest(unit[:cap], priority[:cap])
    return picks
