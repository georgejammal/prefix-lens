"""Last calibration screen for word-level retrieval using a soft alias pool.
No additional language-model or vocabulary projection. Preserve all seven seeds.
"""

import time, sys
from collections import defaultdict
import numpy as np
import torch
from source_data import OUT, SAVE, COUNT, FIT, raw, commit, freeze
from proposals import LENSES
from heldout import read
from experiment import prep, hit_scores, summarize_scores
from competition import get_native
from rank_job import token_info
from lexical import vocab
from prefix_reader import states, routes, standard, lexical_scores, decode
from evidence import surface_features
from blend_job import components
from word_mass import pool


def collect(m, i, fit, params, words, groups, voc, plan, models):
    x, r = raw(m, fit, i)
    e = get_native(m, fit, i, r)
    (W, g, mask), maps, _ = params
    ids = torch.as_tensor(r["ids"], device=W.device)
    valid = (~torch.isin(ids, mask)).cpu().numpy()
    shape = torch.as_tensor(
        surface_features(words, np.asarray(r["ids"]), valid), device=W.device
    )
    archive = dict(index=i, tokens=r["ids"], task=r["task"], item=r["item"])
    for l in LENSES:
        cfg = plan[l]
        c = cfg["context"]
        z = states(x.cuda(), maps if l == "jpp" else None)
        first, branches, tr, mass = routes(
            z, e["layers"], e["last"], e["write"].float().norm(dim=-1)
        )
        cue = (
            lexical_scores(voc[int(c["table"] == "output")], ids, mask, mass, c["mode"])
            * c["strength"]
        )
        k = cfg["linear"]
        a, b, u = components(shape, models[l]["form"])
        shape_score = k["weight"] * (a + b) + k["affix"] * u
        if not fit:
            branches["seven"] = first[torch.arange(7, 100, device=z.device) % 7]
        for source in ["time"] if fit else ["time", "joint", "single", "seven"]:
            s = (torch.cat([first, branches[source]]) * g) @ W.T
            revised = standard(s[7:]) + cue
            for label, extra in [("hidden", 0.0), ("spelling", shape_score)]:
                for name, tau in cfg["grid"][label].items():
                    scores = pool(revised + extra, groups, mask, tau)
                    archive["__".join([l, source, label, name])] = decode(
                        s[:7], scores, mask, words[0]
                    )
    return archive, r["labels"] if fit else None


@torch.inference_mode()
def main(m, stage):
    folder = OUT / m / stage
    source = read(m, "blend", "frozen")
    cv = read(m, "ranker", "crossfit")
    scales = {str(v): v for v in [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0]}
    design = {
        l: dict(
            context=source[l]["context"],
            linear=source[l]["policies"]["full"],
            grid={k: scales for k in ("hidden", "spelling")},
        )
        for l in LENSES
    }
    sig = freeze(folder / "plan.json", design)
    params = prep(m)
    voc = vocab(m, params[0])
    words = token_info(m, len(params[0][0]))
    groups = torch.as_tensor(words[0], device="cuda", dtype=torch.long)
    start = time.time()
    stats = {l: defaultdict(list) for l in LENSES}
    keys = [c + "__" + k for c in ["hidden", "spelling"] for k in scales]
    for i in range(FIT[m]):
        path = SAVE / stage / m / "fit" / f"{i:03d}.npz"
        if not path.is_file():
            data, y = collect(
                m,
                i,
                True,
                params,
                words,
                groups,
                voc,
                design,
                cv["folds"][cv["split"][i]],
            )
            commit(path, dict(signature=sig, **data))
        else:
            _, r = raw(m, True, i)
            y = r["labels"]
        with np.load(path) as a:
            assert str(a["signature"]) == sig
            for l in LENSES:
                ids = np.stack([a[l + "__time__" + k] for k in keys])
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
    scores = {l: summarize_scores(stats[l], keys) for l in LENSES}
    commit(folder / "feedback.json", scores)
    plan = {}
    for l in LENSES:
        selected = {}
        for c in ["hidden", "spelling"]:
            winner = max(
                scales,
                key=lambda k: (
                    scores[l][c + "__" + k][-1],
                    scores[l][c + "__" + k][-2],
                ),
            )
            selected[c] = {"chosen": scales[winner], "fixed": 1.0}
        plan[l] = dict(design[l], grid=selected, model=source[l]["model"])
    sig = freeze(folder / "frozen.json", plan)
    print("LOCKED", sig, {l: plan[l]["grid"] for l in plan}, flush=True)
    models = {l: {"form": plan[l]["model"]} for l in LENSES}
    for i in range(COUNT[m]):
        f = folder / "test" / f"{i:03d}.npz"
        if f.is_file():
            with np.load(f) as a:
                assert str(a["signature"]) == sig
            continue
        archive, _ = collect(m, i, False, params, words, groups, voc, plan, models)
        commit(f, dict(signature=sig, **archive))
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
