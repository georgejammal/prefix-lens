"""Standalone target-blind Prefix Lens. Only NumPy and PyTorch are required.

h [layers, visible tokens, width] ends at the benchmark cutoff.
W [vocab,width], gain [width] are the native unembedding and final RMS gain.
maps[l] [width,width] is optional. Omitting it gives the Logit Lens branch.
block_ids identifies the attention blocks. Write strengths and probabilities
are for the current query only. Slot t=0 is skipped as an anchor when possible.
"""

import numpy as np
import torch
from torch.nn import functional as F


def rms(x):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-12)


def standard(x):
    return (x - x.mean(-1, keepdim=True)) / x.std(
        -1, unbiased=False, keepdim=True
    ).clamp_min(1e-7)


def states(h, maps=None):
    h = h.float()
    if maps is not None:
        h = torch.stack([x @ maps[l].float().T for l, x in enumerate(h)])
    return rms(h.transpose(0, 1).contiguous())


def cached_row(
    query, keys, values, scale, out_weight, gate=None, post_gain=None, eps=1e-6
):
    """One block, one prompt, no padded/hidden keys.
    query [heads,d], keys and values [kv_heads,T,d]. Pass normalized, rotated
    Q/K after native preprocessing. Gate is the post-sigmoid value [heads,d].
    Return attention and per-token write norms, including the output projection.
    """
    assert len(query) % len(keys) == 0 and keys.shape == values.shape
    repeats = len(query) // len(keys)
    k = keys.repeat_interleave(repeats, 0)
    v = values.repeat_interleave(repeats, 0).transpose(0, 1)
    logits = ((query[:, None] @ k.transpose(1, 2)) * scale).squeeze(1)
    p = logits.float().softmax(-1)
    if gate is not None:
        v = v * gate
    pieces = F.linear((v * p.T[:, :, None].to(v.dtype)).flatten(1), out_weight)
    if post_gain is not None:
        inv = (pieces.float().sum(0).square().mean() + eps).rsqrt()
        pieces = (pieces.float() * inv * post_gain.float()).to(v.dtype)
    return p, pieces.float().norm(dim=-1)


def routes(z, block_ids, attention, writes):
    """A fixed 93-point schedule of single states and two-axis mixtures.
    The same anchors, routes and lexical cues are used for the ablation controls.
    """
    T, L, D = z.shape
    assert T >= 2 and L >= 8 and attention.size(-1) == T
    device = z.device
    depth = torch.as_tensor(block_ids, device=device) - 1
    assert depth.min() >= 0 and depth.max() == L - 1
    a = attention.float().mean(1)
    mag = writes.float()
    assert a.shape == mag.shape == (len(depth), T)
    j = torch.arange(93, device=device)
    # Visit every noninitial earlier position before returning to the most recent.
    n = max(1, T - 2)
    pos = T - 2 - (j % n)
    # An irrational rotation spreads depths without tying parity to depth.
    fraction = (0.5 + j * 0.61803398875) % 1.0
    layer = ((0.2 + 0.77 * fraction) * (L - 1)).long().clamp_max(L - 2)
    valid = depth[None, :] > layer[:, None]
    # The current query's attention to the anchor selects higher source layers.
    weight = a[:, pos].T.clamp_min(1e-12) * valid
    weight = weight / weight.sum(1, keepdim=True)
    routed = weight @ z[-1, depth]
    past = z[pos, layer]
    current = z[-1, layer]
    # Toggle once per pass too, so an even prefix length cannot lock a token
    # permanently into one role.
    mixed = ((j + (j // n) * (1 - n % 2)) % 2 == 1)[:, None]

    def pair(x, y):
        return torch.where(mixed, rms(x + y), x)

    seven = torch.tensor(
        [round((L + 1) * i / 8) for i in range(1, 8)], device=device
    ).clamp_max(L - 1)
    seed = z[-1, seven]
    variants = dict(
        current=current,
        single=past,
        layer=pair(current, routed),
        time=pair(past, current),
        joint=pair(past, routed),
    )
    trace = torch.stack([pos, layer, depth[weight.argmax(1)], mixed[:, 0].long()], 1)
    mag = mag / mag.sum(1, keepdim=True).clamp_min(1e-9)
    return seed, variants, trace, weight @ mag


def lexicon(table):
    """Precompute the vocabulary geometry once per model."""
    mean = sum(x.float().sum(0) for x in table.split(2048)) / len(table)
    norm = torch.cat([(x.float() - mean).norm(dim=1) for x in table.split(2048)])
    return table, mean, norm.clamp_min(1e-8)


def lexical_scores(geometry, ids, mask, mass, mode):
    """Build at most one static semantic query per returned mixture.
    Each source token's exact self-similarity is subtracted. A word can still
    be predicted from other words and from the hidden-state score.
    """
    table, mu, norm = geometry
    valid = ~torch.isin(ids, mask)
    if not valid.any():
        valid.fill_(True)
    if mode == "mean":
        weight = torch.ones_like(mass[:1])
    elif mode == "attention":
        weight = mass.sqrt()
    elif mode == "peak":
        weight = mass
    else:
        raise ValueError(mode)
    weight = weight * valid
    weight = weight / weight.sum(1, keepdim=True).clamp_min(1e-9)
    unit = F.normalize(table[ids].float() - mu, dim=-1)
    q = weight @ unit
    score = ((q.to(table.dtype) @ table.T).float() - (q @ mu)[:, None]) / norm
    score.scatter_add_(1, ids[None].expand(len(q), -1), -weight)
    return standard(score)


def ranked(x, mask, k):
    """Deterministic vocabulary ranking. Break equal logits by smaller ID."""
    x = x.index_fill(1, mask, -torch.inf)
    values, ix = x.topk(k + 1, dim=1)
    tied = values[:, k - 1] == values[:, k]
    if tied.any():
        ix[tied] = x[tied].argsort(dim=1, descending=True, stable=True)[:, : k + 1]
    ix = ix[:, :k].sort(1).values
    scores = x.gather(1, ix)
    assert scores.isfinite().all()
    return (
        ix.gather(1, scores.argsort(dim=1, descending=True, stable=True))
        .int()
        .cpu()
        .numpy()
    )


def decode(seed, s, mask, groups=None):
    """Unchanged top tens by default. A group table requests the broader retrieval rule."""
    initial = ranked(seed, mask, 10)
    if groups is None:
        return np.vstack([initial, ranked(s, mask, 10)])
    seen = set(groups[initial].ravel().tolist())
    pred = list(initial)
    for row in ranked(s, mask, min(4096, len(groups) - len(mask) - 1)):
        words = []
        for token in row:
            key = groups[token]
            if key not in seen:
                words.append(token)
                seen.add(key)
                if len(words) == 10:
                    break
        if len(words) < 10:
            raise ValueError("Shortlist exhausted")
        pred.append(words)
    return np.asarray(pred, np.int32)


@torch.inference_mode()
def read_prefix(
    h,
    W,
    gain,
    mask,
    block_ids,
    attention,
    writes,
    *,
    maps=None,
    route="joint",
    groups=None,
    geometry=None,
    ids=None,
    mode="attention",
    strength=0.0,
):
    """One call per prompt. No target, task or correct-answer argument.
    Pass attention [blocks,heads,T] and writes [blocks,T] from cached_row.
    Returns 100 lists of 10 vocabulary IDs, provenance, and the projection count.
    """
    z = states(h, maps)
    seed, vectors, trace, mass = routes(z, block_ids, attention, writes)
    x = torch.cat([seed, vectors[route]])
    logits = (x * gain) @ W.T
    s = logits[7:]
    cost = 100
    if strength:
        aux = lexical_scores(geometry, ids, mask, mass, mode)
        s = standard(s) + strength * aux
        cost += len(aux)
    return decode(logits[:7], s, mask, groups), trace, cost
