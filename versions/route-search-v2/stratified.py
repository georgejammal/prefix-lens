"""Fitting-only ablations for a stratified time x depth search.
All source selection happens before vocabulary projection. Each candidate is decoded once.
"""

import json, sys
from functools import lru_cache
import numpy as np
import torch
from methods import rms
from proposals import order, context, adjusted, LENSES
from routes import fields
from source_data import OUT
from experiment import prep, run_fit


@lru_cache(None)
def halton(n, dim=5):
    # Van der Corput grid with different prime bases for the independent coordinates.
    x = np.arange(1, n + 1, dtype=np.int64)
    out = []
    for p in (2, 3, 5, 7, 11)[:dim]:
        a = x.copy()
        u = np.zeros(n)
        w = 1.0
        while np.any(a):
            w /= p
            u += (a % p) * w
            a //= p
        out.append(u)
    return np.stack(out, axis=0)


def quantile(cdf, u):
    return torch.searchsorted(cdf.contiguous(), u.contiguous()).clamp_max(
        cdf.size(-1) - 1
    )


def norm(mass):
    mass = mass.clamp_min(1e-20)
    return mass / mass.sum(-1, keepdim=True)


def systematic(z, prior, near, extra, maps, lens, cfg):
    T, L, D = z.shape
    d = z.device
    a = fields(extra, maps, lens)
    posmass = cfg.get("importance", "write")
    impact = norm(a[posmass][:, :-1]).mean(0)
    recent = norm(
        torch.arange(T - 1, 0, -1, device=d).float().pow(-cfg.get("exponent", 1.0))
    )
    mix = cfg.get("mix", 0.3)
    cdf = torch.lerp(recent, impact, mix).cumsum(0)
    nr = min(L, cfg.get("current", 24))
    ix = torch.tensor(order(L)[:nr], device=d)
    n = 200 - nr
    u = torch.as_tensor(halton(n), device=d, dtype=z.dtype)
    pos = quantile(cdf, u[0])
    lo, hi = cfg.get("band", [0.16, 0.94])
    depth = ((lo + (hi - lo) * u[1]) * (L - 1)).long().clamp_max(L - 2)
    zz = adjusted(z, near if cfg.get("bg") == "near" else prior, cfg.get("center", 0.0))
    past = zz[pos, depth]
    current = zz[-1]
    layers = torch.tensor(extra["layers"], device=d) - 1
    mode = cfg.get("route", "write")
    if mode in ("pair", "any"):
        if mode == "pair":
            top = depth + 1 + (u[2] * (L - depth - 1)).long()
        else:
            top = (L * (0.15 + 0.83 * u[2])).long()
        ctx = current[top]
    elif mode == "cosine":
        w = context(past, current, depth, cfg.get("tau", 0.05))
        ctx = w @ current
        top = w.argmax(1)
    else:
        valid = layers[None] > depth[:, None]
        w = (
            norm(a[mode][:, pos].T.clamp_min(1e-20).pow(cfg.get("power", 1.0)) * valid)
            * valid
        )
        w = w / w.sum(1, keepdim=True)
        if cfg.get("sample", False):
            top = layers[quantile(w.cumsum(1), u[2, :, None]).squeeze(1)]
            ctx = current[top]
        else:
            ctx = w @ current[layers]
            top = layers[w.argmax(1)]
    # Each extra edge has a fixed rule; no answer-dependent retries.
    kind = cfg.get("second", "none")
    if kind != "none":
        j = (L * (0.15 + 0.8 * u[4])).long()
        if kind == "lookback":
            other = zz[(pos - 1).clamp_min(0), j]
        elif kind == "future":
            other = zz[(pos + 1).clamp_max(T - 1), j]
        elif kind == "layer":
            other = zz[pos, j]
        elif kind == "random":
            other = zz[quantile(cdf, u[3]), j]
        elif kind == "similar":
            reps = torch.nn.functional.normalize(zz[:-1, L // 2], dim=-1)
            sim = reps[pos] @ reps.T
            sim.scatter_(1, pos[:, None], -torch.inf)
            other = zz[sim.argmax(-1), j]
        elif kind == "attend":
            conn = extra["graph"].mean(0)[pos, :-1].clone()
            conn.scatter_(1, pos[:, None], 0.0)
            other = zz[quantile(norm(conn).cumsum(1), u[3, :, None]).squeeze(1), j]
        elif kind == "delta":
            other = zz[pos, (depth - L // 5).clamp_min(0)]
        elif kind == "mean":
            other = zz[:-1].mean(0)[depth]
        else:
            raise ValueError(kind)
        amount = cfg.get("extra", 0.4)
        combined = rms(torch.lerp(past, other, amount))
        past = torch.where((u[3] > 0.20)[:, None], combined, past)
    frac = cfg.get("share", None)
    share = (0.15 + 0.65 * u[3]) if frac is None else torch.full_like(u[3], frac)
    single = cfg.get("single", 0.18)
    share = torch.where(u[4] < single, 0.0, share)
    out = rms(torch.lerp(past, ctx, share[:, None]))
    # Always preserve the seven raw current depths and a control group of singles.
    seeds = torch.cat([z[-1, ix[:7]], current[ix[7:]]])
    fi = torch.stack((ix * 0, ix * 0 + T - 1, ix, ix, ix * 0), 1).float()
    info = torch.stack((1 + (share > 0).long(), pos, depth, top, share), 1)
    return torch.cat((seeds, out)), torch.cat((fi, info))


def design(m):
    feedback = json.loads((OUT / m / "pilot/feedback.json").read_text())
    specs = json.loads((OUT / m / "pilot/plan.json").read_text())
    result = {}
    for l in LENSES:
        k = max(feedback[l], key=lambda k: feedback[l][k][-1])
        base = {a: v for a, v in specs[l][k].items() if a in ("center", "bg")}
        cfg = {
            "default": {},
            "uniform": dict(power=0.0),
            "unweighted": dict(mix=0.0, exponent=0.0),
            "cosine": dict(route="cosine"),
            "pair": dict(route="pair"),
            "any": dict(route="any"),
            "peaks": dict(sample=True),
            "all_current": dict(current=64),
            "few_current": dict(current=7),
            "mostly_past": dict(share=0.28),
            "equal": dict(share=0.5),
            "mostly_current": dict(share=0.68),
            "near": dict(exponent=1.8),
            "far": dict(exponent=0.5),
            "mid": dict(band=[0.22, 0.72]),
            "late": dict(band=[0.48, 0.98]),
            "early": dict(band=[0.06, 0.68]),
            "no_singles": dict(single=0.0),
            "more_singles": dict(single=0.55),
            "no_attention": dict(route="pair", mix=0.0),
            "no_time_mix": dict(single=1.0),
            "native": dict(route="native", importance="native"),
            "graph": dict(route="graph", importance="graph"),
            "values": dict(route="value", importance="value"),
        }
        for mode in [
            "lookback",
            "future",
            "layer",
            "random",
            "similar",
            "attend",
            "delta",
            "mean",
        ]:
            cfg[mode + "_edge"] = dict(
                second=mode, extra=-0.6 if mode in ("delta", "mean") else 0.4
            )
        result[l] = {key: base | x for key, x in cfg.items()}
    return result


@torch.inference_mode()
def main(m, name):
    run_fit(m, name, design(m), prep(m), systematic, True)


if __name__ == "__main__":
    main(*sys.argv[1:])
