"""Exploratory ablation of word shape and orthographic matching.
Learned feature weights come from out-of-fold calibration fits when choosing
the scale and a calibration-only refit at test time. No task is passed in.
"""

import sys, time
import numpy as np
import torch
from collections import defaultdict
from experiment import prep, hit_scores, summarize_scores
from source_data import FIT, COUNT, OUT, SAVE, freeze, raw, commit
from heldout import read
from proposals import LENSES
from competition import get_native
from lexical import vocab
from prefix_reader import states, routes, standard, lexical_scores, decode
from evidence import BASE, SHAPE, surface_features
from rank_job import token_info


def components(shape, model):
    """Separate static type prior, prompt-echo coefficient and affix contribution."""
    size = len(BASE)
    assert model["columns"][size:] == SHAPE
    t = lambda k: shape.new_tensor(model[k][size:])
    term = ((shape - t("center")) / t("scale")).clamp(-7, 7) * t("coefs")
    return torch.stack([term[:, :8].sum(1), term[:, 8], term[:, 9:].sum(1)])


def grid():
    return {
        f"{a}_{b}": dict(weight=a, affix=b)
        for a in [0.0, 0.2, 0.45, 0.8]
        for b in [0.0, 0.2, 0.45, 0.8, 1.25]
    }


def collect(m, fit, i, params, words, voc, policies, models, settings):
    x, r = raw(m, fit, i)
    e = get_native(m, fit, i, r)
    decoder, maps, _ = params
    W, g, mask = decoder
    ids = torch.as_tensor(r["ids"], device=W.device)
    keep = (~torch.isin(ids, mask)).cpu().numpy()
    descriptor = surface_features(words, np.asarray(r["ids"]), keep)
    shape = torch.as_tensor(descriptor, device=W.device)
    archive = dict(index=i, item=r["item"], task=r["task"], tokens=r["ids"])
    for l in LENSES:
        z = states(x.cuda(), maps if l == "jpp" else None)
        seed, branches, trace, mass = routes(
            z, e["layers"], e["last"], e["write"].float().norm(dim=-1)
        )
        if not fit:
            branches["seven"] = seed[torch.arange(7, 100, device=W.device) % 7]
        cue = settings[l]["context"]
        prior = (
            lexical_scores(
                voc[int(cue["table"] == "output")], ids, mask, mass, cue["mode"]
            )
            * cue["strength"]
        )
        terms = components(shape, models[l]["form"])
        for source in ["joint"] if fit else ["joint", "single", "time", "seven"]:
            logits = (torch.cat([seed, branches[source]]) * g) @ W.T
            zscore = standard(logits[7:])
            for name, rule in policies[l].items():
                score = (
                    zscore
                    + prior
                    + rule["weight"] * (terms[0] + terms[1])
                    + rule["affix"] * terms[2]
                )
                tag = l + "__" + source + "__" + name
                archive[tag] = decode(logits[:7], score, mask, words[0])
                if not fit and name == "full":
                    archive[tag + "_plain"] = decode(logits[:7], score, mask)
        if not fit:
            # Direct retrieval diagnostic. Keep the seven baselines and remove
            # the remaining decoded hidden-state scores but retain their cue weights.
            rule = policies[l]["full"]
            score = (
                prior
                + rule["weight"] * (terms[0] + terms[1])
                + rule["affix"] * terms[2]
            )
            archive[l + "__cue"] = decode(
                logits[:7], score.expand(93, -1), mask, words[0]
            )
    return archive, r["labels"] if fit else None


@torch.inference_mode()
def main(m, stage):
    folder = OUT / m / stage
    params = prep(m)
    voc = vocab(m, params[0])
    words = token_info(m, len(params[0][0]))
    context = read(m, "simple", "frozen")
    trained = read(m, "ranker", "frozen")
    cv = read(m, "ranker", "crossfit")
    design = {l: grid() for l in LENSES}
    sig = freeze(
        folder / "plan.json",
        dict(context=context, policies=design, source="ranker.crossfit.form"),
    )
    start = time.time()
    stats = {l: defaultdict(list) for l in LENSES}
    for i in range(FIT[m]):
        f = SAVE / stage / m / "fit" / f"{i:03d}.npz"
        if not f.exists():
            models = cv["folds"][cv["split"][i]]
            data, y = collect(m, True, i, params, words, voc, design, models, context)
            commit(f, dict(signature=sig, **data))
        else:
            _, r = raw(m, True, i)
            y = r["labels"]
        with np.load(f) as a:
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
        choose = lambda possible: max(
            possible, key=lambda k: (scores[l][k][-1], scores[l][k][-2])
        )
        k = choose(scores[l])
        c = design[l][k]
        best_type = choose([j for j, v in design[l].items() if not v["affix"]])
        policies = dict(
            full=c,
            without_affix=dict(c, affix=0.0),
            without_type=dict(c, weight=0.0),
            shape_only=design[l][best_type],
        )
        frozen[l] = dict(
            context=context[l]["context"],
            model=trained[l]["models"]["form"],
            policies=policies,
        )
    sig = freeze(folder / "frozen.json", frozen)
    print("LOCKED", sig, {l: frozen[l]["policies"] for l in LENSES}, flush=True)
    models = {l: {"form": frozen[l]["model"]} for l in LENSES}
    rules = {l: frozen[l]["policies"] for l in LENSES}
    for i in range(COUNT[m]):
        f = folder / "test" / f"{i:03d}.npz"
        if f.is_file():
            with np.load(f) as a:
                assert str(a["signature"]) == sig
            continue
        data, _ = collect(m, False, i, params, words, voc, rules, models, context)
        commit(f, dict(signature=sig, **data))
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
