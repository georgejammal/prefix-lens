"""Target-independent pools. A candidate counts when its vocabulary is scored.
All selected lists have ten entries, and every method uses <=200 vocabulary rows.
"""

from functools import lru_cache
import numpy as np
import torch
import torch.nn.functional as F
from methods import rms
from pooling import order

BUDGETS = (7, 20, 50, 100)
LENSES = ("jpp", "logit")


@lru_cache(maxsize=192)
def covering(t, l, n=200, lo=0.0, hi=1.0, recent=1.0, skip=0):
    # Area-covering sequence on the prefix x depth rectangle. Lower index breaks ties.
    y, x = np.mgrid[skip : t - 1, round(lo * (l - 1)) : round(hi * (l - 1))]
    xy = np.stack(
        [
            ((t - 2 - y.ravel()) / max(t - 2 - skip, 1)) ** (1.0 / recent),
            (x.ravel() - x.min()) / max(1, x.max() - x.min()),
        ],
        1,
    )
    index = int(np.square(xy - [0.3, 0.6]).sum(1).argmin())
    d = np.full(len(xy), np.inf)
    keep = []
    for _ in range(min(n, len(xy))):
        keep.append(int(y.flat[index] * l + x.flat[index]))
        d = np.minimum(d, np.square(xy - xy[index]).sum(1))
        index = int(d.argmax())
    return tuple((keep * ((n - 1) // len(keep) + 1))[:n])


def summarize(z):
    # A prompt gets equal weight irrespective of its token count.
    return torch.stack([z[-1], z[:-1].mean(0)])


def backgrounds(z, bank, exclude):
    T, L, D = z.shape
    # Within each prompt, average cosine agreement over depth, keeping time roles separate.
    q = summarize(z)
    sim = torch.einsum("fld,ld->f", bank[:, 0], q[0]) / (D * L)
    sim = sim.clone()
    if exclude is not None:
        sim[exclude] = -torch.inf

    def avg(w):
        return (w @ bank.flatten(1)).view(2, L, D)

    prior = avg(
        (sim * 0.0).nan_to_num(0).masked_fill(~sim.isfinite(), -torch.inf).softmax(0)
    )
    near = avg((sim / 0.04).softmax(0))
    return prior, near


def context(earlier, current, depth, tau=0.05):
    scores = F.normalize(earlier, dim=1) @ F.normalize(current, dim=1).T
    allowed = torch.arange(len(current), device=scores.device)[None, :] > depth[:, None]
    s = (scores / tau).masked_fill(~allowed, -torch.inf)
    return s.softmax(1)


def adjusted(z, bg, coef):
    if coef == 0:
        return z
    cur, old = bg
    return torch.cat((rms(z[:-1] - coef * old), rms(z[-1:] - coef * cur)))


def grid(z, prior, near, cfg):
    """Return vectors + provenance [role, token, depth, primary layer, context fraction].
    The seven benchmark depths are deliberately unaltered; subsequent vectors can be centered.
    """
    T, L, D = z.shape
    dev = z.device
    ids = lambda x: torch.as_tensor(x, device=dev, dtype=torch.long)
    shift = cfg.get("center", 0.0)
    bg = {"fit": prior, "near": near, "self": summarize(z)}[cfg.get("bg", "fit")]
    zz = adjusted(z, bg, shift)
    current = zz[-1]
    nr = cfg.get("current", 24)
    ix = ids(order(L)[:nr])
    assert len(ix) == nr and 7 <= nr <= L
    seeds = torch.cat([z[-1, ix[:7]], current[ix[7:]]])
    seed_info = torch.stack(
        [
            torch.zeros_like(ix),
            torch.full_like(ix, T - 1),
            ix,
            ix,
            torch.zeros_like(ix),
        ],
        1,
    ).float()
    n = 200 - nr
    idx = ids(
        covering(
            T,
            L,
            n,
            cfg.get("lo", 0.0),
            cfg.get("hi", 1.0),
            cfg.get("recent", 1.0),
            cfg.get("skip", 0),
        )
    )
    pos, depth = idx // L, idx % L
    j = torch.arange(n, device=dev)
    past = zz.flatten(0, 1)[idx]
    mode = cfg.get("route", "cosine")
    if mode == "pair":
        # A low-discrepancy jump among strictly upper layers.
        pick = depth + 1 + ((j * 0.61803398875).remainder(1) * (L - depth - 1)).long()
        alpha = F.one_hot(pick, L).float()
    elif mode == "uniform":
        alpha = (torch.arange(L, device=dev)[None, :] > depth[:, None]).float()
        alpha = alpha / alpha.sum(1, keepdim=True)
    elif mode == "diffusion":
        # Two-hop transitions on a bipartite graph, prior states <-> current depths.
        alpha = context(past, current, depth, cfg.get("tau", 0.05))
        back = alpha.T / alpha.T.sum(-1, keepdim=True).clamp_min(1e-9)
        path = alpha @ (back @ alpha)
        alpha = (0.5 * alpha + 0.5 * path) * (alpha > 0)
        alpha = alpha / alpha.sum(1, keepdim=True)
    elif mode == "delta":
        # A change at an earlier layer may precede the current representation.
        alpha = context(past, current, depth, cfg.get("tau", 0.05))
        past = rms(past - 0.65 * zz[pos, (depth - L // 6).clamp_min(0)])
    else:
        assert mode == "cosine"
        alpha = context(past, current, depth, cfg.get("tau", 0.05))
    shares = cfg.get("shares", [0.0, 0.3, 0.5, 0.7])
    w = z.new_tensor(shares)[j % len(shares)]
    values = torch.lerp(past, alpha @ current, w[:, None])
    info = torch.stack([1 + (w > 0).long(), pos, depth, alpha.argmax(1), w], 1)
    return torch.cat([seeds, rms(values)]), torch.cat([seed_info, info])


def select(ids, limit=100, keep=7, *, max_candidates=200):
    """Maximum coverage of token identities in unchanged top tens. No label inputs.
    All methods keep the first seven lists as a control, followed by largest marginal gain.
    """
    n, k = ids.shape
    assert n <= max_candidates and k == 10 and 0 <= keep <= limit <= min(100, n)
    _, inv = np.unique(ids, return_inverse=True)
    inv = inv.reshape(ids.shape)
    available = np.ones(inv.max() + 1, dtype=np.int16)
    used = np.zeros(n, dtype=bool)
    result = []
    for j in range(limit):
        if j < keep:
            ix = j
        else:
            reward = available[inv].sum(1)
            reward[used] = -1
            ix = int(reward.argmax())
        available[inv[ix]] = 0
        used[ix] = True
        result.append(ix)
    return np.array(result, dtype=np.int16)


def pilot():
    return {
        "uniform": dict(route="uniform"),
        "pair": dict(route="pair"),
        "lookback": {},
        "single": dict(shares=[0.0]),
        "soft": dict(tau=0.2, shares=[0.3, 0.55]),
        "sharp": dict(tau=0.01, shares=[0.3, 0.55]),
        "central": dict(lo=0.18, hi=0.90, skip=1),
        "recent": dict(lo=0.15, hi=0.94, skip=1, recent=2.0),
        "graph": dict(route="diffusion"),
        "delta": dict(route="delta"),
        **{
            f"{bg}_{v}": dict(center=v, bg=bg)
            for bg in ["fit", "near", "self"]
            for v in [0.45, 0.8, 1.0]
        },
    }
