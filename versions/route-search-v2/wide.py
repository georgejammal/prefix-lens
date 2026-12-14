"""Freeze a shared bank with 200 projections. Preserve shortlist evidence for tree ranking."""

import sys, time
import numpy as np
import torch
from source_data import FIT, COUNT, OUT, SAVE, raw, commit, freeze
from proposals import select, backgrounds
from competition import make_vectors, get_native
from experiment import prep, views
from novelty import diversify


def plans():
    return {
        "recent": dict(
            family="grid",
            config=dict(
                lo=0.15, hi=0.94, skip=1, recent=2.0, shares=[0.0, 0.32, 0.55, 0.7]
            ),
        ),
        "signal": dict(
            family="strata",
            config=dict(
                current=24,
                route="write",
                importance="write",
                sample=True,
                exponent=1.5,
                mix=0.45,
                single=0.40,
                band=[0.2, 0.95],
            ),
        ),
    }


def bank(z, bg, e, maps, lens, plan):
    a, ta = make_vectors(z, bg, e, maps, lens, plan["recent"])
    b, tb = make_vectors(z, bg, e, maps, lens, plan["signal"])
    # Only these 200 rows are scored. The same real states support the two lenses.
    return torch.cat([a[:112], b[24:112]]), torch.cat([ta[:112], tb[24:112]])


@torch.inference_mode()
def main(m, stage):
    plan = plans()
    sig = freeze(OUT / m / stage / "plan.json", plan)
    decoder, maps, b = prep(m)
    head = decoder[0]
    norms = head.norm(dim=1)
    commit(SAVE / stage / m / "norms.npz", dict(norms=norms.cpu().numpy()))
    start = time.time()
    for fit in [True, False]:
        for i in range(FIT[m] if fit else COUNT[m]):
            dst = SAVE / stage / m / ("fit" if fit else "test") / f"{i:03d}.npz"
            if dst.exists():
                with np.load(dst) as f:
                    assert str(f["signature"]) == sig
                continue
            x, r = raw(m, fit, i)
            e = get_native(m, fit, i, r)
            archive = dict(
                signature=sig,
                index=i,
                task=r["task"],
                item=r["item"],
                tokens=np.array(r["ids"]),
            )
            for lens, z in views(x, maps).items():
                f = backgrounds(z, b[lens], i if fit else None)
                v, trace = bank(z, f, e, maps, lens, plan)
                assert v.shape == (200, z.shape[-1]) and torch.isfinite(v).all()
                ids, val = diversify(v, decoder)
                # The cached rank is exact. Feature logit magnitudes use FP16 for storage.
                archive[lens + "_ids"] = ids
                archive[lens + "_val"] = val.astype(np.float16)
                archive[lens + "_select"] = select(ids[:, :10])
                archive[lens + "_trace"] = trace.cpu().numpy()
            commit(dst, archive)
            if i % 25 == 0:
                print(
                    "fit" if fit else "test",
                    i,
                    round(time.time() - start, 1),
                    flush=True,
                )
        commit(
            OUT / m / stage / ("fit.json" if fit else "complete.json"),
            dict(signature=sig, count=i + 1),
        )
    print("DONE", m, stage, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
