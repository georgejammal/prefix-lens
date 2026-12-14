"""Calibrate strength on one joint schedule. Carry it to all matched controls."""

import sys, time
from collections import defaultdict
import numpy as np
import torch
from source_data import OUT, SAVE, COUNT, FIT, freeze, commit, raw
from proposals import LENSES
from competition import get_native
from experiment import prep, hit_scores, summarize_scores
from lexical import vocab
from prefix_reader import states, routes, lexical_scores, standard, decode, read_prefix

ARMS = ["current", "single", "layer", "time", "joint"]


def grid():
    return {
        f"{kind}_{mix}_{a}": dict(table=kind, mode=mix, strength=a)
        for kind in ["input", "output"]
        for mix in ["mean", "attention", "peak"]
        for a in [0.25, 0.65, 1.2, 2.0]
    }


def compute(m, fit, i, params, voc, groups, configs):
    x, r = raw(m, fit, i)
    e = get_native(m, fit, i, r)
    (W, g, mask), maps, _ = params
    ids = torch.as_tensor(r["ids"], device=W.device)
    archive = dict(index=i, item=r["item"], task=r["task"], tokens=r["ids"])
    h = x.cuda().float()
    args = e["layers"], e["last"], e["write"].float().norm(dim=-1)
    cues = {}
    for l in LENSES:
        selected = maps if l == "jpp" else None
        z = states(h, selected)
        first, branches, trace, mass = routes(z, *args)
        archive[l + "__trace"] = trace.cpu().numpy()
        for branch in ["joint"] if fit else ARMS:
            logits = (torch.cat([first, branches[branch]]) * g) @ W.T
            base = standard(logits[7:])
            key = l + "__" + branch + "__"
            if not fit:
                archive[key + "raw"] = decode(logits[:7], logits[7:], mask)
                archive[key + "word"] = decode(logits[:7], logits[7:], mask, groups)
            for name, c in configs[l].items():
                k = c["table"], c["mode"]
                if k not in cues:
                    cues[k] = lexical_scores(
                        voc[int(k[0] == "output")], ids, mask, mass, k[1]
                    )
                s = base + c["strength"] * cues[k]
                archive[key + name] = decode(logits[:7], s, mask, groups)
                if not fit:
                    archive[key + "cue_raw"] = decode(logits[:7], s, mask)
                    if i % 50 == 0 and branch == "joint":
                        check, tr, cost = read_prefix(
                            h,
                            W,
                            g,
                            mask,
                            *args,
                            maps=selected,
                            groups=groups,
                            geometry=voc[int(k[0] == "output")],
                            ids=ids,
                            mode=k[1],
                            strength=c["strength"],
                        )
                        assert (
                            cost <= 200
                            and np.array_equal(check, archive[key + name])
                            and torch.equal(tr, trace)
                        )
    return archive, r["labels"] if fit else None


@torch.inference_mode()
def main(m, stage):
    folder = OUT / m / stage
    params = prep(m)
    voc = vocab(m, params[0])
    with np.load(OUT / m / "centroid/groups.npz") as a:
        groups = a["groups"]
    design = {l: grid() for l in LENSES}
    sig = freeze(folder / "plan.json", design)
    stats = {l: defaultdict(list) for l in LENSES}
    start = time.time()
    for i in range(FIT[m]):
        path = SAVE / stage / m / "fit" / f"{i:03d}.npz"
        if not path.exists():
            data, y = compute(m, True, i, params, voc, groups, design)
            commit(path, dict(signature=sig, **data))
        else:
            _, r = raw(m, True, i)
            y = r["labels"]
        with np.load(path) as a:
            assert str(a["signature"]) == sig
            for l in LENSES:
                ids = np.stack([a[l + "__joint__" + k] for k in design[l]])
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
    scores = {l: summarize_scores(stats[l], design[l]) for l in LENSES}
    commit(folder / "feedback.json", scores)
    frozen = {}
    for l in LENSES:
        best = max(scores[l], key=lambda k: (scores[l][k][-1], scores[l][k][-2]))
        frozen[l] = {"context": design[l][best]}
    sig = freeze(folder / "frozen.json", frozen)
    print("LOCKED", sig, frozen, flush=True)
    for i in range(COUNT[m]):
        dest = folder / "test" / f"{i:03d}.npz"
        if dest.is_file():
            with np.load(dest) as f:
                assert str(f["signature"]) == sig
            continue
        data, _ = compute(m, False, i, params, voc, groups, frozen)
        commit(dest, dict(signature=sig, **data))
        if i % 40 == 0:
            print("test", i, round(time.time() - start, 1), flush=True)
    commit(
        folder / "complete.json",
        dict(
            signature=sig,
            count=COUNT[m],
            peak_gb=torch.cuda.max_memory_allocated() / 1e9,
            standalone_checks=list(range(0, COUNT[m], 50)),
        ),
    )
    print("DONE", m, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
