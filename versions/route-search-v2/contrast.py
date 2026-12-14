"""Exploratory strict-top-ten contrast over the last available source depths.
The vocabulary head and mask are fixed. All interventions operate on vectors before decoding.
"""

import sys, time
from collections import defaultdict
import numpy as np
import torch
from proposals import select, LENSES, backgrounds
from methods import rms, decode
from source_data import FIT, COUNT, OUT, SAVE, commit, raw, freeze
from experiment import prep, views, hit_scores, summarize_scores
from novelty import diversify, distinct
from competition import make_vectors


def options():
    d = {"baseline": dict(kind="none", amount=0.0)}
    for k in [
        "mature",
        "local",
        "drift",
        "slope",
        "earliest",
        "background",
        "shared",
        "both",
        "reference",
    ]:
        for s in [0.2, 0.45, 0.7]:
            d[f"{k}_{s}"] = dict(kind=k, amount=s)
    for c in (1, 3, 8, 16):
        for s in (0.45, 0.9):
            d[f"pc{c}_{s}"] = dict(kind="pca", components=c, amount=s)
    return d


def bases(z, bg, extra, maps, lens):
    # A single bank of independent current reads, older reads and mixtures.
    T, L, D = z.shape
    base = dict(family="grid", config=dict(lo=0.15, hi=0.94, skip=1, recent=2.0))
    v, trace = make_vectors(z, bg, extra, maps, lens, base)
    t = trace[:, 1].long()
    d = trace[:, 2].long()
    prev = (d - max(1, L // 7)).clamp_min(0)
    last = rms(z[:, -3:].mean(1))
    z[t, d]
    ref = {
        "none": v,
        "mature": last[-1:].expand_as(v),
        "local": last[t],
        "drift": rms(z[t, d] - last[t]),
        "slope": rms(z[t, d] - z[t, prev]),
        "earliest": z[t, 0],
        "background": rms(z[:-1].mean(0)[d]),
        "shared": rms(z[t].mean(1)),
        "both": rms(last[-1:] + last[t]),
        "reference": rms(bg[0][0][d] + bg[0][1][d]),
    }
    # Estimate the nuisance subspace on this prompt alone. Work on a 200 x 200 Gram matrix.
    eigen, U = torch.linalg.eigh(v @ v.T)
    for n in (1, 3, 8, 16):
        q = U[:, -n:]
        ref["pc" + str(n)] = q @ (q.T @ v)
    return v, trace, ref


def transform(v, refs, cfg):
    mode = cfg["kind"]
    name = "pc" + str(cfg["components"]) if mode == "pca" else mode
    scale = cfg["amount"] * (1 if mode in ("drift", "slope") else -1)
    out = rms(v + scale * refs[name])
    out[:7] = v[:7]
    return out


def scores_for(v, refs, policies, decoder):
    ids = []
    cfg = list(policies.values())
    for j in range(0, len(cfg), 6):
        vectors = torch.cat([transform(v, refs, c) for c in cfg[j : j + 6]])
        assert torch.isfinite(vectors).all()
        ids.extend(decode(vectors, *decoder).cpu().numpy().reshape(-1, 200, 10))
    pred = np.stack(ids)
    return dict(ids=pred, chosen=np.stack([select(rows) for rows in pred]))


@torch.inference_mode()
def main(m, stage):
    folder = OUT / m / stage
    cfg = options()
    sig = freeze(folder / "plan.json", cfg)
    decoder, maps, bank = prep(m)
    start = time.time()
    track = {l: defaultdict(list) for l in LENSES}
    for i in range(FIT[m]):
        path = SAVE / stage / m / "fit" / f"{i:03d}.npz"
        x, r = raw(m, True, i)
        if not path.exists():
            archive = dict(signature=sig)
            for lens, z in views(x, maps).items():
                v, tr, refs = bases(z, backgrounds(z, bank[lens], i), {}, maps, lens)
                result = scores_for(v, refs, cfg, decoder)
                archive[lens] = result["ids"][
                    np.arange(len(cfg))[:, None], result["chosen"]
                ]
            commit(path, archive)
        with np.load(path) as f:
            assert str(f["signature"]) == sig
            for lens in LENSES:
                ids = f[lens]
                record = dict(
                    ids=ids, chosen=np.broadcast_to(np.arange(100), ids.shape[:2])
                )
                track[lens][r["task"]].append(hit_scores(record, r["labels"]))
        if i % 10 == 0:
            print("fit", i, round(time.time() - start, 1), flush=True)
    feedback = {l: summarize_scores(track[l], cfg) for l in LENSES}
    commit(folder / "feedback.json", feedback)
    plan = {}
    for l, d in feedback.items():
        leaders = {}
        for group, kinds in {
            "final": ["mature", "local", "both"],
            "increment": ["slope", "drift"],
            "subspace": ["pca"],
            "context": ["reference", "earliest", "shared", "background"],
        }.items():
            name = max(
                (k for k, c in cfg.items() if c["kind"] in kinds),
                key=lambda k: (d[k][-1], d[k][-2]),
            )
            leaders[group] = cfg[name]
        plan[l] = leaders
    sig = freeze(folder / "frozen.json", plan)
    print("LOCKED", sig, plan, flush=True)
    for i in range(COUNT[m]):
        dest = folder / "test" / f"{i:03d}.npz"
        if dest.is_file():
            with np.load(dest) as f:
                assert str(f["signature"]) == sig
            continue
        x, r = raw(m, False, i)
        archive = dict(
            signature=sig, task=r["task"], item=r["item"], index=i, tokens=r["ids"]
        )
        for lens, z in views(x, maps).items():
            v, tr, refs = bases(z, backgrounds(z, bank[lens], None), {}, maps, lens)
            archive[lens + "__trace"] = tr.cpu().numpy()
            for name, c in plan[lens].items():
                vec = transform(v, refs, c)
                ids, _ = diversify(vec, decoder)
                take = select(ids[:, :10])
                k = lens + "__" + name + "__"
                archive[k + "raw"] = ids[:, :10]
                archive[k + "selection"] = take
                archive[k + "plain"] = ids[take, :10]
                archive[k + "unique"] = distinct(ids[take], ids[take])
        commit(dest, archive)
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
    print("DONE", m, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
