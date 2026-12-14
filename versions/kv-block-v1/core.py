"""One frozen pair order, three alternatives for the second vector only."""

import numpy as np
import torch
from torch.nn import functional as F
from reader import rms, sample

ARMS = ("isolated", "residual_mlp", "marginal_mlp")


# Test isolated writes against residual and MLP alternatives for the same 1,000 pairs.


def pairs(n, blocks, length, index):
    # sample() subtracts seven from the budget. Reserve no standalone rows here.
    xyz = sample(n, blocks, length, index, budget=1007)
    assert xyz.shape == (1000, 3) and np.unique(xyz, axis=0).shape == xyz.shape
    assert np.all((xyz[:, 2] > 0) & (xyz[:, 2] < length))
    return xyz


def finish(kind, mlp, norm, mid):
    # The isolated OLMo writes already include the shared attention RMS scale.
    if kind == "olmo":
        return mid + norm(mlp(mid))
    assert kind == "qwen"
    return mid + mlp(norm(mid))


def readouts(kind, current, embedding, writes, blocks, coords, maps, tails, audit):
    """Use BF16 block math, FP32 subtraction, transport and mixture.

    current[l] is the last token's OUTPUT of block l. writes[b,p] is the
    previous token p's contribution at block blocks[b], including native gating
    or normalization. The current token's own write is kept only for audits.
    """
    assert current.dtype == writes.dtype == torch.bfloat16
    assert writes.shape[0] == len(blocks)
    n, d = current.shape
    assert len(maps) == n and writes.shape[-1] == d
    pos = np.searchsorted(blocks, coords[:, 1])
    assert np.array_equal(np.asarray(blocks)[pos], coords[:, 1])
    # Gather each requested (attention layer, lag) once. No access to labels.
    sources, reverse = np.unique(coords[:, 1:], axis=0, return_inverse=True)
    device = current.device
    reverse = torch.as_tensor(reverse.reshape(-1), device=device)
    a = torch.as_tensor(coords[:, 0], device=device, dtype=torch.long)
    if kind == "qwen":
        # Match the archived 1,000-pair Qwen control's matrix multiplication.
        z = torch.bmm(current.float()[:, None], maps.transpose(1, 2)).squeeze(1)
        mw = maps.index_select(0, torch.as_tensor(blocks, device=device))
        zw = torch.bmm(writes[:, :-1].flip(1).float().contiguous(), mw.transpose(1, 2))
        del mw
    else:
        z = torch.empty((n, d), device=device, dtype=torch.float32)
    packed, checks = [], []
    for b, layer in enumerate(blocks):
        j = int(layer)
        idx = sources[sources[:, 0] == j, 1]
        lag = torch.as_tensor(idx, device=device, dtype=torch.long)
        c = writes[b].index_select(0, writes.size(1) - 1 - lag)
        # Reuse the current-state transport in all three arms.
        if kind == "olmo":
            base = torch.cat([current[j : j + 1], c]).float() @ maps[j].T
            z[j] = base[0]
            original = base[1:]
        else:
            original = zw[b].index_select(0, lag - 1)
        if not len(idx):
            continue
        x = current[j - 1] if j > 0 else embedding
        assert x is not None and x.shape == (d,) and x.dtype == torch.bfloat16
        mlp, norm = tails[j]
        # Evaluate F(x) once and F(x + c_p) once per distinct prior token.
        y = finish(kind, mlp, norm, torch.cat([x[None], x + c]))
        modified = y[1:].float()
        delta = modified - y[0].float()
        both = (torch.cat([modified, delta]) @ maps[j].T).chunk(2)
        packed.append(torch.stack((original, *both)))
        if audit:
            # Including all writes should reconstruct the native block output,
            # subject to attention reduction order and BF16 rounding.
            full = x + writes[b].float().sum(0).to(x.dtype)
            reconstructed = finish(kind, mlp, norm, full[None])
            checks.append(
                F.cosine_similarity(reconstructed.float(), current[j : j + 1].float())
            )
    right = torch.cat(packed, dim=1)
    assert right.shape == (3, len(sources), d)
    assert torch.isfinite(right).all() and torch.isfinite(z).all()
    if checks:
        checks = torch.cat(checks).cpu().numpy()
        assert np.min(checks) > 0.90, checks
    # A zero marginal at BF16 yields a zero right vector. Keep that slot,
    # never substitute another pair, and log all such positions.
    zero = (right.abs().amax(-1) == 0).index_select(1, reverse)
    left = rms(z.index_select(0, a))
    mixed = 0.5 * left[None] + 0.5 * rms(right).index_select(1, reverse)
    assert mixed.shape == (3, 1000, d) and torch.isfinite(mixed).all()
    return mixed, dict(
        zero_right=zero.cpu().numpy(),
        unique_sources=len(sources),
        reconstruction_cosine=np.asarray(checks, dtype=np.float32),
    )
