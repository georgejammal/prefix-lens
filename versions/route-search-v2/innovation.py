"""Pure hidden-space ablation. No words or scored predictions feed back into vectors.
Add local temporal or causal-graph innovations to the calibration-selected schedule.
"""

import sys, time
import numpy as np
import torch
from source_data import COUNT, OUT, raw, commit, freeze
from proposals import LENSES, select, backgrounds
from methods import rms, decode
from experiment import prep, views, run_fit
from heldout import read
from competition import make_vectors, get_native


def design(m):
    selected = read(m, "final", "frozen")
    return {
        l: {
            f"{kind}_{a}": dict(
                mode=kind, amount=a, source=selected[l]["strict"]["spec"]
            )
            for kind in ["time", "window", "graph", "graph_detail", "bridge", "slope"]
            for a in [0.25, 0.55, 0.9]
        }
        for l in LENSES
    }


def base(z, prior, near, e, maps, l, cfg):
    key = "reference_" + l
    if key not in e:
        T, L, D = z.shape
        v, tr = make_vectors(z, (prior, near), e, maps, l, cfg["source"])
        t = tr[:, 1].long()
        d = tr[:, 2].long()
        local = z[t, d]
        # Predecessors one to four tokens back, with strict prefix masking.
        offsets = torch.arange(1, 5, device=z.device)
        ix = (t[:, None] - offsets).clamp_min(0)
        window = z[ix, d[:, None]].mean(1)
        prev = z[ix[:, 0], d]
        # Follow the native directed graph from each source. Remove self edges
        # for the context estimator and fall back to the anchor if t=0.
        depth = torch.as_tensor(e["layers"], device=z.device) - 1
        b = (depth[None, :] - d[:, None]).abs().argmin(1)
        causal = e["graph"][b, t].float()
        positions = torch.arange(T, device=z.device)[None]
        causal = causal * (positions < t[:, None])
        causal = causal / causal.sum(1, keepdim=True).clamp_min(1e-10)
        reference = torch.einsum("nt,tnd->nd", causal, z[:, d])
        reference = torch.where((t > 0)[:, None], rms(reference), local)
        lower = (d - max(1, L // 8)).clamp_min(0)
        # A source-specific change above what preceding context already explains.
        drift = local - z[t, lower]
        common = z[ix[:, 0], d] - z[ix[:, 0], lower]
        delta = dict(
            time=local - prev,
            window=local - rms(window),
            graph=local - reference,
            graph_detail=drift - common,
            bridge=z[-1, d] - reference,
            slope=drift,
        )
        e[key] = v, tr, delta
    return e[key]


def build(z, prior, near, e, maps, l, cfg):
    v, tr, delta = base(z, prior, near, e, maps, l, cfg)
    change = rms(delta[cfg["mode"]])
    # Leave the seven controls and every other proposal untouched.
    n = torch.arange(len(v), device=z.device)
    edit = (n >= 7) & (n % 2 == 0)
    y = torch.where(edit[:, None], rms(v + cfg["amount"] * change), v)
    return y, torch.cat([tr, edit[:, None]], dim=1)


@torch.inference_mode()
def main(m, stage):
    params = prep(m)
    folder = OUT / m / stage
    settings = design(m)
    feedback = run_fit(m, stage, settings, params, builder=build, native=True)
    picked = {}
    for l in LENSES:
        picked[l] = {}
        for name, modes in [
            ("time", ["time", "window"]),
            ("graph", ["graph", "graph_detail", "bridge"]),
            ("depth", ["slope"]),
        ]:
            keys = [k for k, cfg in settings[l].items() if cfg["mode"] in modes]
            k = max(keys, key=lambda k: (feedback[l][k][-1], feedback[l][k][-2]))
            picked[l][name] = settings[l][k]
    sig = freeze(folder / "frozen.json", picked)
    print("LOCKED", sig, picked, flush=True)
    start = time.time()
    decoder, maps, bank = params
    for i in range(COUNT[m]):
        f = folder / "test" / f"{i:03d}.npz"
        if f.exists():
            with np.load(f) as a:
                assert str(a["signature"]) == sig
            continue
        x, r = raw(m, False, i)
        e = get_native(m, False, i, r)
        archive = dict(
            signature=sig, index=i, tokens=r["ids"], task=r["task"], item=r["item"]
        )
        for l, z in views(x, maps).items():
            bg = backgrounds(z, bank[l], None)
            for name, cfg in picked[l].items():
                v, tr = build(z, *bg, e, maps, l, cfg)
                ids = decode(v, *decoder).cpu().numpy()
                k = l + "__" + name + "__"
                archive[k + "raw"] = ids
                archive[k + "chosen"] = select(ids)
                archive[k + "trace"] = tr.cpu().numpy()
        commit(f, archive)
        if i % 40 == 0:
            print("test", i, round(time.time() - start, 1), flush=True)
    commit(
        folder / "complete.json",
        dict(
            signature=sig,
            count=COUNT[m],
            peak_gb=torch.cuda.max_memory_allocated() / 1e9,
        ),
    )
    print("FINISHED", m)


if __name__ == "__main__":
    main(*sys.argv[1:])
