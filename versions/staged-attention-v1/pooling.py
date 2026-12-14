"""Token- and layer-aware pooling. No target, label, task name or token ID is an input."""

from functools import lru_cache

import torch
import torch.nn.functional as F
from methods import rms

# The first seven queries use exactly the base temperature and mixture share.
# Later seven-query passes perturb temperature and context odds in a fixed order.
OFFSETS = (
    (1, 1),
    (0.4, 2),
    (2.5, 0.5),
    (0.15, 0.5),
    (6, 2),
    (0.4, 0.5),
    (2.5, 2),
    (0.08, 4),
    (12, 0.25),
    (1.0, 4),
    (1.0, 0.25),
    (0.15, 1),
    (6, 1),
    (0.4, 4),
    (2.5, 0.25),
)


# Study attention pooling, score temperature, direction and the relative roles of mixing
# across time and depth.


@lru_cache(maxsize=8)
def order(count):
    if count < 7:
        return list(range(count))
    first = [round((count + 1) * k / 8) for k in range(1, 8)]
    if count == 7:
        first = list(range(count))
    if max(first) >= count:
        first = [round((count - 1) * k / 6) for k in range(7)]
    # Fill uncovered depths in a spread-out, fixed order.
    remaining = set(range(count)) - set(first)
    while remaining:
        new = max(remaining, key=lambda x: (min(abs(x - y) for y in first), -x))
        first.append(new)
        remaining.remove(new)
    return first


@lru_cache(maxsize=48)
def layout(T, L, route, n, device):
    assert L >= 7 and T >= 2 and n <= 100
    backward = route in ("upper", "forward")
    choices = order(L)
    if backward:
        choices = [v for v in choices if v < L - 1]
    elif route == "lower":
        choices = [v for v in choices if v > 0]
    a = torch.tensor([choices[i % len(choices)] for i in range(n)], device=device)
    # Stratify earlier queries over visible positions even when only seven lists are requested.
    early = [
        min(T - 2, int(((i % 7 + 0.5) / 7 + (i // 7) * 0.38196601125) % 1 * (T - 1)))
        for i in range(n)
    ]
    t = torch.tensor(early, device=device) if backward else torch.full_like(a, T - 1)
    ids = torch.arange(T * L, device=device)[None, :]
    pos, depth = ids // L, ids % L
    past = pos < T - 1
    same = depth == a[:, None]
    if route == "layer":
        allowed = (~past) & (~same)
    elif route == "time":
        allowed = past & same
    elif route == "cross":
        allowed = past & ~same
    elif route == "past":
        allowed = past.expand_as(same)
    elif route == "joint":
        allowed = past | ~same
    elif route == "lower":
        allowed = past & (depth < a[:, None])
    elif route == "upper":
        allowed = (~past) & (depth > a[:, None])
    elif route == "forward":
        allowed = (pos > t[:, None]) & (depth > a[:, None])
    elif route == "uniform_pairs":
        # Deterministic, label-independent control. One current and one historical endpoint.
        allowed = (
            ids
            == torch.tensor(
                [p * L + ((i * 17 + 3 + i // 7) % L) for i, p in enumerate(early)],
                device=device,
            )[:, None]
        )
    else:
        raise ValueError(route)
    return t * L + a, allowed


def similarities(flat, index, allowed, kind):
    if kind == "center":
        # Algebraically subtract the per-query eligible mean from each operand without
        # materializing [readouts, tokens*layers, width].
        keep = allowed.to(flat.dtype)
        q = flat[index]
        mean = (keep @ flat + q) / (keep.sum(1, keepdim=True) + 1)
        qc = F.normalize(q - mean, dim=1)
        dot = qc @ flat.T - (qc * mean).sum(1, keepdim=True)
        keynorm = (
            flat.square().sum(1)[None, :]
            + mean.square().sum(1, keepdim=True)
            - 2 * (mean @ flat.T)
        )
        return (dot * torch.rsqrt(keynorm.clamp_min(1e-7))).clamp(-1.0, 1.0)
    if kind == "split":
        # Four disjoint feature subspaces, with a different subspace for each query.
        sim = flat.new_empty(allowed.shape)
        for j in range(4):
            keys = F.normalize(flat[:, j::4], dim=1)
            sim[j::4] = keys[index[j::4]] @ keys.T
        return sim
    keys = F.normalize(flat, dim=1)
    sim = keys[index] @ keys.T
    if kind == "cos":
        return sim
    if kind == "novel":
        return -sim
    raise ValueError(kind)


def normalize(scores, allowed, family, T, L):
    if family == "mean":
        return allowed.to(scores.dtype) / allowed.sum(1, keepdim=True)
    scores = scores.masked_fill(~allowed, -torch.inf)
    if family == "softmax":
        return scores.softmax(-1)
    if family in ("top2", "top8"):
        k = min(int(family[3:]), scores.shape[-1])
        # Keep ties at the threshold to avoid arbitrary choices on equal similarities.
        edge = scores.topk(k, dim=-1).values[:, -1:]
        return scores.masked_fill(scores < edge, -torch.inf).softmax(-1)
    if family == "sparsemax":
        x = (scores - scores.amax(-1, keepdim=True)).clamp_min(-2.0)
        sorted_x = x.sort(descending=True).values
        k = torch.arange(1, x.shape[-1] + 1, device=x.device, dtype=x.dtype)
        c = sorted_x.cumsum(-1) - 1.0
        count = (k * sorted_x > c).sum(-1, keepdim=True).clamp_min(1)
        threshold = c.gather(1, count - 1) / count
        return (x - threshold).clamp_min(0.0)
    if family in ("by_token", "by_layer"):
        # Token- or layer-level competition uses peak evidence, then conditional softmax.
        cube = scores.view(-1, T, L)
        axis = 2 if family == "by_token" else 1
        peak = cube.amax(axis, keepdim=True)
        group = peak.softmax(3 - axis)
        conditional = cube.masked_fill(~peak.isfinite(), 0.0).softmax(axis)
        return (group * conditional).reshape_as(scores)
    raise ValueError(family)


def mix(z, recipes, n):
    """Calculate once per unique mask/metric and batch all final weighted sums."""
    T, L, _D = z.shape
    flat = z.flatten(0, 1)
    dev = z.device
    offset = z.new_tensor([OFFSETS[i // 7] for i in range(n)])
    pos = torch.arange(T * L, device=dev)[None, :]
    layouts, similarity = {}, {}
    all_alpha, anchors, shares, value_weights = [], [], [], []
    for r in recipes:
        if r.route not in layouts:
            layouts[r.route] = layout(T, L, r.route, n, dev)
        idx, eligible = layouts[r.route]
        key = r.route, r.metric
        if key not in similarity:
            similarity[key] = similarities(flat, idx, eligible, r.metric)
        scores = similarity[key] / (r.tau * offset[:, 0:1])
        if r.bias in ("recent", "distant"):
            decay = (pos // L - idx[:, None] // L).abs().float().log1p()
            scores = scores + (-1.0 if r.bias == "recent" else 1.0) * decay
        elif r.bias == "mid_depth":
            scores = scores - 2.0 * ((pos % L) / (L - 1) - 0.5).abs()
        alpha = normalize(scores, eligible, r.pool, T, L)
        odds = (
            offset[:, 1:2]
            if r.route != "uniform_pairs"
            else torch.ones_like(offset[:, 1:2])
        )
        shares.append(r.share * odds / (1.0 - r.share + r.share * odds))
        all_alpha.append(alpha)
        if r.background:
            # Signed value contrast, with the same eligibility as the attention.
            uniform = eligible.to(alpha.dtype) / eligible.sum(1, keepdim=True)
            value_weights.append(alpha - r.background * uniform)
        else:
            value_weights.append(alpha)
        anchors.append(idx)
    alpha = torch.cat(all_alpha)
    anchor = torch.cat(anchors)
    share = torch.cat(shares)
    blend = torch.lerp(flat[anchor], torch.cat(value_weights) @ flat, share)
    return rms(blend), anchor, alpha, share


def stats(index, alpha, share, T, L):
    """Ablatable source masses, entropy, lag, and eight largest context weights."""
    pos = torch.arange(T * L, device=index.device)[None, :]
    same_pos = pos // L == index[:, None] // L
    same_layer = pos % L == index[:, None] % L
    prior = pos // L < index[:, None] // L
    lag = (pos // L - index[:, None] // L).abs()
    mass = lambda b: (alpha * b).sum(1)
    entropy = -(alpha * alpha.clamp_min(1e-30).log()).sum(1)
    summary = torch.stack(
        [
            share[:, 0],
            mass(same_pos),
            mass(same_layer),
            mass(~same_pos & ~same_layer),
            mass(prior),
            mass(lag),
            entropy,
            alpha.amax(1),
        ],
        dim=1,
    )
    val, idx = alpha.topk(8, dim=1)
    return summary, idx, val
