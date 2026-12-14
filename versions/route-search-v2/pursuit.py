"""Online coverage pursuit. The ranker is always the original output head.
Each update is a small ridge solve in the span of previously returned word directions.
"""

import torch
from methods import top10


def initial(x, W, mask, k=2048):
    logits = x @ W.T
    original = top10(logits.clone(), mask)
    std = logits.std(1, unbiased=False)
    logits[:, mask] = -torch.inf
    val, ix = logits.topk(k + 1, dim=1)
    # Convert even exact ties to the benchmark's canonical order.
    edge = val[:, -2] == val[:, -1]
    if edge.any():
        ix[edge] = logits[edge].argsort(dim=1, descending=True, stable=True)[:, : k + 1]
    ix = ix[:, :k].sort(1).values
    vals = logits.gather(1, ix)
    order = vals.argsort(dim=1, descending=True, stable=True)
    return original, ix.gather(1, order), vals.gather(1, order), std


def ridge(U, amount, ridge=0.05):
    # Minimum norm regularized fit U delta = amount.
    G = U @ U.transpose(-1, -2)
    diag = G.diagonal(dim1=-2, dim2=-1)
    diag.add_(ridge * diag.mean(-1, keepdim=True).clamp_min(1e-7))
    c = torch.linalg.solve_ex(G, amount.unsqueeze(-1), check_errors=False).result
    return (U.transpose(-1, -2) @ c).squeeze(-1)


def search(v, decoder, groups, policies, batch=4):
    """Vectorize all settings at once. Individual algorithms never share returned tokens."""
    W, gain, mask = decoder
    device = W.device
    x = v[:100] * gain
    raw, idx, val, std = initial(x, W, mask)
    setting = list(policies.values())
    p = len(setting)
    table = torch.stack([torch.arange(len(groups), device=device), groups])
    groupid = torch.as_tensor([int(c["word"]) for c in setting], device=device)
    alpha = x.new_tensor([c["alpha"] for c in setting])[:, None, None]
    margin = x.new_tensor([c["margin"] for c in setting])[:, None, None]
    track = torch.zeros(p, len(groups), device=device, dtype=torch.bool)
    track.scatter_(1, table[groupid[:, None], raw[:7].long().flatten()[None]], True)
    out = [raw[:7][None].expand(p, -1, -1)]
    shifts = []
    fresh = []
    maxrank = []
    for start in range(7, len(x), batch):
        sl = slice(start, start + batch)
        orig = x[sl]
        n = len(orig)
        code = table[groupid[:, None, None], idx[sl][None]]
        used = track.gather(1, code.flatten(1)).view(p, n, -1)
        # Threshold is the tenth ID whose word has not been returned in earlier batches.
        # It is used to set the size of the hidden edit only. Final lists are unrestricted.
        room = (~used).int().cumsum(-1)
        t = (room >= 10).int().argmax(2, keepdim=True)
        fresh.append(room[:, :, -1])
        maxrank.append(t.squeeze(2))
        logits = val[sl][None].expand(p, -1, -1)
        threshold = logits.gather(2, t)
        u = (logits - threshold + margin * std[sl][None, :, None]).clamp_min(0)
        u = u.masked_fill(~used, 0.0)
        # Bound the solve size by 48 directions per query. Unused slots are zeroed.
        amount, col = u.topk(48, dim=-1)
        ids = idx[sl][None].expand(p, -1, -1).gather(2, col)
        U = W[ids] * (amount > 0)[..., None]
        change = alpha * ridge(U, amount)
        y = orig[None] - change
        out.append(top10(y.flatten(0, 1) @ W.T, mask).reshape(p, n, 10))
        shifts.append(change.norm(dim=2) / orig.norm(dim=1)[None].clamp_min(1e-8))
        track.scatter_(1, table[groupid[:, None], out[-1].long().flatten(1)], True)
    assert torch.cat(fresh, 1).min() >= 10
    ratio = torch.cat(shifts, 1)
    assert ratio.isfinite().all()
    return (
        torch.cat(out, 1).cpu().numpy(),
        ratio.cpu().numpy(),
        torch.cat(maxrank, 1).cpu().numpy(),
        raw.cpu().numpy(),
    )
