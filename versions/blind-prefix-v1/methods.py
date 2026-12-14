"""Target-blind readouts. No evaluation labels or target names enter this module."""

from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F

BUDGETS = (7, 20, 50, 100)
ARMS = ("layer", "time", "cross", "prefix", "joint")
METHODS = ("attention", "rrf", "coverage")
K = 60
L = 7


# Select candidate readouts without intermediate labels at inference. Compare orders and
# budget truncation under a shared grader.


def bank(centered=False):
    """Balanced deterministic prefixes. First seven share tau=.05 and lambda=1."""
    temps = (0.05, 0.01, 0.2, 0.005, 1.0)
    scales = (1.0, 0.25, 4.0, 0.5, 2.0)
    return [
        (int((i + 3 * b) % L), temps[b % 5], scales[(b + b // 5) % 5], centered)
        for b in range(25)
        for i in range(L)
    ]


def rms(x):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-12)


def project(blocks, maps, layers):
    z = torch.stack([h @ maps[d].T for d, h in zip(layers, blocks, strict=True)])
    return rms(z.transpose(0, 1).contiguous())


def top10(scores, mask):
    """Vocab ties favor the smaller ID, including at the top-10 boundary."""
    scores.index_fill_(1, mask, -torch.inf)
    v, ix = scores.topk(11, dim=1)
    ids = ix[:, :10].sort(1).values
    order = scores.gather(1, ids).argsort(dim=1, descending=True, stable=True)
    ids = ids.gather(1, order)
    boundary = v[:, 9] == v[:, 10]
    if boundary.any():
        ids[boundary] = scores[boundary].argsort(dim=1, descending=True, stable=True)[
            :, :10
        ]
    return ids.int()


def decode(x, head, gain, mask):
    return torch.cat([top10(F.linear(b * gain, head), mask) for b in x.split(64)])


def reciprocal(z, head, gain, mask):
    """Full per-state vocabulary rankings, cached once. Zero mass on exclusions."""
    flat = z.flatten(0, 1)
    rr = flat.new_empty((len(flat), len(head)))
    values = (
        K + torch.arange(1, len(head) + 1, device=z.device, dtype=z.dtype)
    ).reciprocal()
    for out, x in zip(rr.split(32), flat.split(32), strict=True):
        logits = F.linear(x * gain, head)
        logits.index_fill_(1, mask, -torch.inf)
        order = logits.argsort(dim=1, descending=True, stable=True)
        out.scatter_(1, order, values.expand_as(order))
        out.index_fill_(1, mask, 0.0)
    return rr.view(*z.shape[:2], len(head))


def attention_weights(z, recipes, arm):
    """Return current anchors and a normalized attention row over (position, depth)."""
    T, D, _ = z.shape
    assert D == L and T >= 2 and arm in ARMS
    a, tau, strength, centered = zip(*recipes)
    a = torch.tensor(a, device=z.device)
    tau = z.new_tensor(tau)[:, None]
    strength = z.new_tensor(strength)[:, None]
    flat = z.flatten(0, 1)
    norm = F.normalize(flat, dim=-1)
    sim = (norm[-L:] @ norm.T)[a]
    ids = torch.arange(len(flat), device=z.device)[None, :]
    past = ids < len(flat) - L
    same = ids % L == torch.arange(L, device=z.device)[:, None]
    eligible = {
        "layer": ~past & ~same,
        "time": past & same,
        "cross": past & ~same,
        "prefix": past.expand_as(same),
        "joint": past | ~same,
    }[arm]
    if any(centered):
        # For each anchor, only allowed states and the anchor can affect its mean.
        keep = (eligible | (~past & same)).to(z.dtype)
        mean = (keep @ flat) / keep.sum(1, keepdim=True)
        cn = F.normalize(flat[None, :, :] - mean[:, None, :], dim=-1)
        query = F.normalize(z[-1] - mean, dim=-1)
        centered_sim = torch.bmm(cn, query[:, :, None]).squeeze(-1)
        sim = torch.where(
            torch.tensor(centered, device=z.device)[:, None], centered_sim[a], sim
        )
    alpha = (sim / tau).masked_fill_(~eligible[a], -torch.inf).softmax(dim=-1)
    return a, strength, alpha


def rank_pool(rr, a, alpha, scale, arm, recipes):
    """RRF uses the best eligible depth per earlier position for each word.
    The attention mass at that position is the sum over its eligible depths.
    Other depths at the current position contribute as independent lists.
    """
    t = len(rr)
    masses = alpha.view(len(a), t, L)
    out = rr[-1, a]
    if arm in ("joint", "layer"):
        out.addmm_(scale * masses[:, -1], rr[-1])
    if arm == "layer":
        return out
    weights = masses[:, :-1].sum(2) * scale
    if arm in ("prefix", "joint"):
        return out.addmm_(weights, rr[:-1].amax(1))
    for anchor in range(L):
        rows = [i for i, r in enumerate(recipes) if r[0] == anchor]
        if not rows:
            continue
        if arm == "time":
            votes = rr[:-1, anchor]
        else:
            eligible = [i for i in range(L) if i != anchor]
            votes = rr[:-1, eligible].amax(1)
        out[rows] += weights[rows] @ votes
    return out


def predict(z, head, gain, mask, recipes, arm, rr=None):
    a, scale, alpha = attention_weights(z, recipes, arm)
    if rr is None:
        mixed = z[-1, a] + scale * (alpha @ z.flatten(0, 1))
        ids = decode(rms(mixed), head, gain, mask)
    else:
        ids = top10(rank_pool(rr, a, alpha, scale, arm, recipes), mask)
    return ids, alpha


def greedy(hit, task_and_n, n=100):
    """Fit only. Rows = fit targets. Columns = frozen recipes.
    Maximize macro recall, then break ties by diminishing repeated coverage.
    """
    task_n = Counter(task for task, _ in task_and_n)
    # Convert target counts to prompt counts for the exact benchmark weighting.
    prompts = {
        task: round(sum(1 / k for t, k in task_and_n if t == task)) for task in task_n
    }
    w = np.array([1 / (len(prompts) * prompts[t] * k) for t, k in task_and_n])
    assert np.isclose(w.sum(), 1) and len(w) == hit.shape[0] and n <= hit.shape[1]
    count = np.zeros(len(w), dtype=np.int32)
    unused = np.ones(hit.shape[1], dtype=bool)
    log = []
    for _ in range(n):
        gains = (w * (count == 0)) @ hit
        repeat = (w / (1.0 + count)) @ hit
        choices = np.flatnonzero(unused)
        best = choices[
            np.lexsort(
                (choices, -repeat[choices].round(14), -gains[choices].round(14))
            )[0]
        ]
        count += hit[:, best].astype(np.int32)
        unused[best] = False
        log.append(
            {
                "index": int(best),
                "gain": float(gains[best]),
                "fit_recall": float(w[count > 0].sum()),
            }
        )
    return log
