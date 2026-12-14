"""Stage online threshold fits on the fitting cohort. Compare three source banks."""

import time, sys
import numpy as np
import torch
from collections import defaultdict
from source_data import FIT, COUNT, SAVE, OUT, raw, commit, freeze
from experiment import views, prep, backgrounds, summarize_scores, hit_scores
from competition import get_native, make_vectors
from proposals import LENSES
from surface import plan as common
from heldout import read
from pursuit import search


def plans(m):
    grid = {
        f"{a}_{b}_{w}": dict(alpha=a, margin=b, word=bool(w))
        for a, b in [(0.8, 0.1), (1.1, 0.2), (1.35, 0.35), (1.6, 0.6)]
        for w in [0, 1]
    }
    return {
        l: dict(
            source=read(m, "final", "frozen")[l]["strict"]["spec"],
            options=grid,
            batch=4,
        )
        for l in LENSES
    }


def compute(m, fit, i, params, groups, settings):
    x, r = raw(m, fit, i)
    e = get_native(m, fit, i, r)
    decoder, maps, bank = params
    archive = dict(index=i, task=r["task"], item=r["item"], tokens=r["ids"])
    for lens, z in views(x, maps).items():
        cfg = settings[lens]
        bg = backgrounds(z, bank[lens], i if fit else None)
        regs = {"chosen": cfg["source"]}
        if not fit:
            regs.update(seven=common()["seven"], native=common()["native"])
        for name, source in regs.items():
            v, tr = make_vectors(z, bg, e, maps, lens, source)
            if len(v) < 100:
                v = v[torch.arange(100, device=v.device) % len(v)]
            key = lens + "__" + name + "__"
            y, magnitude, rank, seed = search(
                v, decoder, groups, cfg["options"], cfg["batch"]
            )
            archive[key + "ids"] = y
            archive[key + "raw"] = seed
            archive[key + "ratio"] = magnitude
            archive[key + "threshold"] = rank
            archive[key + "trace"] = tr[:100].cpu().numpy()
    return archive, r["labels"] if fit else None


@torch.inference_mode()
def main(m, stage):
    folder = OUT / m / stage
    spec = plans(m)
    sig = freeze(folder / "plan.json", spec)
    params = prep(m)
    with np.load(OUT / m / "centroid/groups.npz") as a:
        groups = torch.from_numpy(a["groups"]).cuda().long()
    stats = {l: defaultdict(list) for l in LENSES}
    start = time.time()
    for i in range(FIT[m]):
        path = SAVE / stage / m / "fit" / f"{i:03d}.npz"
        if not path.is_file():
            data, y = compute(m, True, i, params, groups, spec)
            commit(path, dict(signature=sig, **data))
        else:
            _, r = raw(m, True, i)
            y = r["labels"]
        with np.load(path) as a:
            assert str(a["signature"]) == sig
            for l in LENSES:
                ids = a[l + "__chosen__ids"]
                stats[l][str(a["task"])].append(
                    hit_scores(
                        dict(
                            ids=ids,
                            chosen=np.broadcast_to(np.arange(100), ids.shape[:2]),
                        ),
                        y,
                    )
                )
        if i % 10 == 0:
            print("fit", i, round(time.time() - start, 1), flush=True)
    scores = {l: summarize_scores(stats[l], spec[l]["options"]) for l in LENSES}
    commit(folder / "feedback.json", scores)
    selected = {}
    for l in LENSES:
        k = max(scores[l], key=lambda k: (scores[l][k][-1], scores[l][k][-2]))
        selected[l] = dict(
            source=spec[l]["source"],
            batch=4,
            options={"greedy": spec[l]["options"][k]},
            controls={name: common()[name] for name in ["native", "seven"]},
        )
    sig = freeze(folder / "frozen.json", selected)
    print("LOCKED", sig, selected, flush=True)
    for i in range(COUNT[m]):
        dest = folder / "test" / f"{i:03d}.npz"
        if dest.exists():
            with np.load(dest) as a:
                assert str(a["signature"]) == sig
            continue
        archive, _ = compute(m, False, i, params, groups, selected)
        commit(dest, dict(signature=sig, **archive))
        if i % 20 == 0:
            print("test", i, round(time.time() - start, 1), flush=True)
    commit(
        folder / "complete.json",
        dict(
            signature=sig,
            count=COUNT[m],
            peak_gb=torch.cuda.max_memory_allocated() / 1e9,
        ),
    )
    print("DONE", m)


if __name__ == "__main__":
    main(*sys.argv[1:])
