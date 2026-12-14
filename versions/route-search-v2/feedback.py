"""Greedy hidden-space feedback using already-read tokens.
The only masked IDs are the fixed benchmark mask. At every step the vocabulary head
is unchanged. These feedback vectors are a different method from plain pooling.
"""

import sys
import numpy as np
import torch
from torch.nn import functional as F
from methods import decode
from proposals import select, LENSES
from novelty import schedule
from competition import make_vectors, run, plans as baseplans


def ridge_shift(x, head, seen, kind, amount, ridge):
    # x lives *after* the norm gain. W contains unscaled head rows, so the
    # regularizer chooses a short update in the decoder's own coordinate system.
    W = head[torch.unique(seen)]
    energy = W.square().sum(1).clamp_min(1e-8)
    if kind == "centroid":
        return x - amount * (W / energy[:, None]).sum(0)
    if kind == "centered":
        W = F.normalize(W, dim=-1)
        return x - amount * F.normalize(W.sum(0), dim=0) * x.norm(dim=1, keepdim=True)
    if kind == "projection":
        y = amount * (W @ x.T)
    elif kind == "cap":
        old = W @ x.T
        y = amount * (old - old.mean(0)).clamp_min(0)
    elif kind == "shift":
        y = W.new_full((len(W), 1), amount)
    else:
        raise ValueError(kind)
    gram = W @ W.T
    gram.diagonal().add_(energy * ridge)
    return x - torch.linalg.solve_ex(gram, y, check_errors=False).result.T @ W


def predict(v, decoder, cfg, visible):
    head, gain, mask = decoder
    n = cfg.get("n", 100)
    chunks = []
    if cfg["mode"] == "prompt":
        x = v[:n] * gain
        x[7:] = ridge_shift(x[7:], head, visible, "projection", cfg["amount"], 0.1)
        assert torch.isfinite(x).all()
        output = decode(x, head, torch.ones_like(gain), mask)
    else:
        for sl in schedule(n, cfg.get("batch", 16)):
            x = v[sl] * gain
            if chunks:
                seen = torch.cat(chunks).flatten()
                x = ridge_shift(
                    x, head, seen, cfg["mode"], cfg["amount"], cfg.get("ridge", 0.1)
                )
            if not torch.isfinite(x).all():
                raise ValueError("nonfinite feedback")
            chunks.append(decode(x, head, torch.ones_like(gain), mask))
        output = torch.cat(chunks)
    a = output.cpu().numpy()
    idx = select(a) if len(a) > 100 else np.arange(len(a))
    return a[idx], idx


def plans(m):
    base = baseplans(m)
    policies = {
        "soft_projection": dict(mode="projection", amount=0.4),
        "projection": dict(mode="projection", amount=0.9),
        "shift2": dict(mode="shift", amount=2.0),
        "shift5": dict(mode="shift", amount=5.0),
        "shift8": dict(mode="shift", amount=8.0),
        "shift5_fine": dict(mode="shift", amount=5.0, batch=5),
        "shift5_long": dict(mode="shift", amount=5.0, n=200),
        "cap": dict(mode="cap", amount=1.0),
        "gradient1": dict(mode="centroid", amount=1.0),
        "gradient3": dict(mode="centroid", amount=3.0),
        "unit": dict(mode="centered", amount=0.2),
        "input": dict(mode="prompt", amount=1.0, n=200),
    }
    return {l: {"source": base[l]["recent"], "policies": policies} for l in LENSES}


def provider(z, bg, e, maps, lens, specs, decoder, visible):
    v, trace = make_vectors(z, bg, e, maps, lens, specs["source"])
    return {
        k: predict(v, decoder, c, torch.as_tensor(visible, device=v.device))
        for k, c in specs["policies"].items()
    }


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], plans(sys.argv[1]), provider)
