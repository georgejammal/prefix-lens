"""Isolate what time and depth add to the learned ranker, holding all learned
parameters, surface features, attention routes and scorer fixed per model.
"""

import sys, time
from collections import defaultdict
import numpy as np
import torch
from source_data import OUT, SAVE, FIT, COUNT, commit, freeze, raw
from competition import get_native, make_vectors
from proposals import backgrounds, LENSES
from experiment import prep, views, hit_scores, summarize_scores
from lexical import vocab, standard
from rank_job import token_info, shared
from surface import plan as schedules
from evidence import assemble, predict
from heldout import read
from prefix_reader import decode


def alternatives(v, z, tr, full):
    yield "joint", v
    if not full:
        return
    # Preserve the identical 24 current readouts. Hold the nominal readout
    # categories in the classifier fixed under the intervention.
    pos, low = tr[24:, 1].long(), tr[24:, 2].long()
    share = tr[24:, 4, None]
    from methods import rms

    single = z[pos, low]
    for name, tail in [
        ("single", single),
        ("time", rms(torch.lerp(single, z[-1, low], share))),
    ]:
        yield name, torch.cat([v[:24], tail])
    # Reuse each anchor depth but move its state to the current position.
    # A fixed current-only seven control cycles the seven baseline vectors.
    current = z[-1, low]
    yield "current", torch.cat([v[:24], current])
    yield "seven", v[torch.arange(100, device=z.device) % 7]


def calculate(m, i, fitset, params, words, voc, models, configs):
    x, r = raw(m, fitset, i)
    decoder, maps, bank = params
    W, g, mask = decoder
    e = get_native(m, fitset, i, r)
    context = shared(voc, mask, r["ids"], e, words)
    archive = dict(index=i, item=r["item"], tokens=r["ids"], task=r["task"])
    for l, z in views(x, maps).items():
        bg = backgrounds(z, bank[l], i if fitset else None)
        v, tr = make_vectors(z, bg, e, maps, l, schedules()["native"])
        tr = tr[:100]
        model = models[l]["form"]
        for name, vec in alternatives(v[:100], z, tr, not fitset):
            raw_scores = (vec * g) @ W.T
            scores = standard(raw_scores)
            X = assemble(scores, tr, [voc[1][2], voc[0][2]], context)
            latent = predict(X, model)
            prefix = l + "__" + name + "__"
            for policy, c in configs[l].items():
                col = 0 if c["signal"] == "input" else 4
                cue = standard(context[:, col][None])
                nudge = c["beta"] * latent + c["alpha"] * cue
                archive[prefix + policy] = decode(
                    raw_scores[:7], scores[7:] + nudge, mask, words[0]
                )
    return archive, r["labels"] if fitset else None


def design(m):
    out = {}
    for l, p in read(m, "surface", "frozen").items():
        signal, a = next(v for v in p["prefix"]["policies"].values() if v[0] != "none")
        assert signal in ("input", "output")
        out[l] = {
            f"{b}_{f}": dict(signal=signal, beta=b, alpha=f * a)
            for b in (0.0, 0.2, 0.4, 0.65, 1.0)
            for f in (0.0, 0.5, 1.0, 1.5)
        }
    return out


@torch.inference_mode()
def main(m, stage):
    folder = OUT / m / stage
    menu = design(m)
    sig = freeze(folder / "plan.json", menu)
    cv = read(m, "ranker", "crossfit")
    trained = read(m, "ranker", "frozen")
    params = prep(m)
    voc = vocab(m, params[0])
    words = token_info(m, len(params[0][0]))
    stats = {l: defaultdict(list) for l in LENSES}
    start = time.time()
    for i in range(FIT[m]):
        f = SAVE / stage / m / "fit" / f"{i:03d}.npz"
        if not f.exists():
            a, y = calculate(
                m, i, True, params, words, voc, cv["folds"][cv["split"][i]], menu
            )
            commit(f, dict(signature=sig, **a))
        else:
            _, r = raw(m, True, i)
            y = r["labels"]
        with np.load(f) as a:
            assert str(a["signature"]) == sig
            for l in LENSES:
                ids = np.stack([a[l + "__joint__" + k] for k in menu[l]])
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
    scores = {l: summarize_scores(stats[l], menu[l]) for l in LENSES}
    commit(folder / "feedback.json", scores)
    plan = {}
    for l in LENSES:
        best = max(scores[l], key=lambda k: (scores[l][k][-1], scores[l][k][-2]))
        plan[l] = dict(
            model=trained[l]["models"]["form"],
            policies=dict(
                chosen=menu[l][best],
                learned=menu[l]["0.65_0.0"],
                lexical=menu[l]["0.0_1.0"],
                balanced=menu[l]["0.4_0.5"],
            ),
        )
    sig = freeze(folder / "frozen.json", plan)
    print("LOCKED", sig, {l: plan[l]["policies"] for l in LENSES}, flush=True)
    models = {l: {"form": plan[l]["model"]} for l in LENSES}
    config = {l: plan[l]["policies"] for l in LENSES}
    for i in range(COUNT[m]):
        dest = folder / "test" / f"{i:03d}.npz"
        if dest.exists():
            with np.load(dest) as a:
                assert str(a["signature"]) == sig
            continue
        a, _ = calculate(m, i, False, params, words, voc, models, config)
        # Match the earlier learned scores exactly, no refitting on held-out data.
        with np.load(OUT / m / "ranker/test" / f"{i:03d}.npz") as f:
            for l in LENSES:
                a[l + "__mismatch"] = int(
                    np.sum(a[l + "__joint__learned"] != f[l + "__form_word"])
                )
        commit(dest, dict(signature=sig, **a))
        if i % 40 == 0:
            print("test", i, round(time.time() - start, 1), flush=True)
    commit(
        folder / "complete.json",
        dict(
            signature=sig,
            count=COUNT[m],
            replay=True,
            peak_gb=torch.cuda.max_memory_allocated() / 1e9,
        ),
    )
    print("DONE", m)


if __name__ == "__main__":
    main(*sys.argv[1:])
