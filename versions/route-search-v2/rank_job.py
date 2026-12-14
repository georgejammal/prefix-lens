"""Fit one small linear model per decoder on its original calibration prompts.
All candidate features are computed before using any labels. One model per feature
block, plus fixed aggregation controls at matched projection and list budgets.
"""

import time, sys
from collections import defaultdict
import numpy as np
import torch
from tokenizers import Tokenizer
from source_data import (
    OUT,
    FIT,
    COUNT,
    ROOT,
    REV,
    SAVE,
    raw,
    commit,
    freeze,
    save_pt,
    load,
)
from proposals import LENSES, backgrounds
from experiment import views, prep, hit_scores, summarize_scores
from competition import get_native, make_vectors
from lexical import vocab, affinity
from surface import ranked, retrieve, plan as schedules
from evidence import (
    dictionary,
    surface_features,
    standard,
    training_sample,
    fit,
    predict,
    assemble,
    SIZES,
    COLUMNS,
)


def token_info(m, n):
    tag = "Qwen--Qwen3.6-27B" if m == "qwen" else "allenai--Olmo-3-7B-Instruct"
    f = ROOT / "hf/hub" / ("models--" + tag) / "snapshots" / REV[m] / "tokenizer.json"
    tok = Tokenizer.from_file(str(f))
    vocab_size = tok.get_vocab_size()
    return dictionary(
        tok.decode([i], skip_special_tokens=False) if i < vocab_size else ""
        for i in range(n)
    )


def shared(voc, mask, tokens, extra, words):
    ids = torch.as_tensor(tokens, device=mask.device)
    allowed = ~torch.isin(ids, mask)
    if not allowed.any():
        allowed.fill_(True)
    impact = extra["write"].float().norm(dim=-1)
    impact = (
        (impact / impact.sum(1, keepdim=True).clamp_min(1e-8)).mean(0)[allowed].sqrt()
    )
    impact /= impact.sum().clamp_min(1e-8)
    features = []
    for source in voc:
        a = affinity(source, ids)[allowed]
        features.extend([a.mean(0), a.amax(0), a[-1], impact @ a])
    form = surface_features(words, np.asarray(tokens), allowed.cpu().numpy())
    return torch.cat(
        [torch.stack(features, 1), torch.as_tensor(form, device=ids.device)], 1
    )


@torch.no_grad()
def observations(m, fitset, i, params, voc, words):
    decoder, maps, bank = params
    W, g, mask = decoder
    x, r = raw(m, fitset, i)
    e = get_native(m, fitset, i, r)
    context = shared(voc, mask, r["ids"], e, words)
    cost = 100 + 2 * len(r["ids"])
    assert cost <= 200
    for lens, z in views(x, maps).items():
        v, tr = make_vectors(
            z,
            backgrounds(z, bank[lens], i if fitset else None),
            e,
            maps,
            lens,
            schedules()["native"],
        )
        s = (v[:100] * g) @ W.T
        seed = ranked(s[:7], mask, k=10)
        zscore = standard(s)
        X = assemble(zscore, tr[:100], [voc[1][2], voc[0][2]], context)
        yield lens, r, seed, zscore[7:], X


def folds(models, m):
    n = FIT[m]
    rng = np.random.default_rng(804)
    split = rng.permutation(n) % 4
    train = []
    for f in [0, 1, 2, 3, None]:
        part = {}
        keep = np.arange(n) if f is None else np.flatnonzero(split != f)
        for l in LENSES:
            x = torch.stack([models[j][l][0] for j in keep]).cuda()
            y = torch.stack([models[j][l][1] for j in keep]).cuda()
            part[l] = {key: fit(x, y, p) for key, p in SIZES.items()}
            del x, y
        train.append(part)
    return split.tolist(), train


def predict_all(X, base, seed, models, choices, mask, groups, direct=False):
    pool = {}
    out = {}
    for name, c in choices.items():
        family = c["family"]
        if family not in pool:
            pool[family] = predict(X, models[family])
        score = pool[family][None]
        if c["scale"] is None:
            # This control is a single classification ranking after the seven baselines.
            order = ranked(score, mask)
            tail = np.repeat(order, 93, axis=0)
        else:
            tail = ranked(base + c["scale"] * score, mask)
        pred = retrieve(
            np.concatenate(
                [np.pad(seed, ((0, 0), (0, tail.shape[1] - 10)), mode="edge"), tail]
            ),
            groups,
        )
        out[name + "__word"] = pred
        if c["scale"] is not None:
            out[name + "__plain"] = np.vstack([seed, tail[:, :10]])
    return out


def main(m, stage):
    folder = OUT / m / stage
    params = prep(m)
    W, g, mask = params[0]
    voc = vocab(m, params[0])
    words = token_info(m, len(W))
    print("Built word features", len(words[0]), flush=True)
    with np.load(OUT / m / "centroid/groups.npz") as f:
        assert np.array_equal(words[0], f["groups"])
    start = time.time()
    candidates = {
        f"{name}_{v}": dict(family=name, scale=v)
        for name in SIZES
        for v in (0.25, 0.65, 1.5)
    }
    design = dict(
        source=schedules()["native"],
        columns=COLUMNS,
        settings=candidates,
        fold_seed=804,
    )
    sig = freeze(folder / "plan.json", design)
    samples = []
    for i in range(FIT[m]):
        f = SAVE / stage / m / "samples" / f"{i:03d}.pt"
        if not f.exists():
            data = {"signature": sig}
            for l, r, seed, base, X in observations(m, True, i, params, voc, words):
                data[l] = training_sample(X, r["labels"], mask, 102 + i)
            save_pt(f, data)
        data = load(f)
        assert data["signature"] == sig
        samples.append(data)
        if i % 20 == 0:
            print("sample", i, round(time.time() - start, 1), flush=True)
    split, trained = folds(samples, m)
    del samples
    commit(folder / "crossfit.json", dict(split=split, folds=trained[:-1]))
    stats = {l: defaultdict(list) for l in LENSES}
    for i in range(FIT[m]):
        f = SAVE / stage / m / "validation" / f"{i:03d}.npz"
        if not f.is_file():
            archive = {"signature": sig}
            for l, r, seed, base, X in observations(m, True, i, params, voc, words):
                preds = predict_all(
                    X, base, seed, trained[split[i]][l], candidates, mask, words[0]
                )
                archive[l] = np.stack(list(preds.values()))
                archive[l + "_names"] = np.array(list(preds))
            commit(f, archive)
        else:
            _, r = raw(m, True, i)
        with np.load(f) as a:
            assert str(a["signature"]) == sig
            for l in LENSES:
                keys = a[l + "_names"].tolist()
                ids = a[l]
                stats[l][r["task"]].append(
                    hit_scores(
                        dict(
                            ids=ids,
                            chosen=np.broadcast_to(np.arange(100), ids.shape[:2]),
                        ),
                        r["labels"],
                    )
                )
        if i % 10 == 0:
            print("oof", i, round(time.time() - start, 1), flush=True)
    report = {l: summarize_scores(stats[l], keys) for l in LENSES}
    commit(folder / "feedback.json", report)
    frozen = {}
    for l in LENSES:
        policies = {}
        for fam in SIZES:
            for rule in ["word", "plain"]:
                best = max(
                    (k for k, v in candidates.items() if v["family"] == fam),
                    key=lambda k: (
                        report[l][k + "__" + rule][-1],
                        report[l][k + "__" + rule][-2],
                    ),
                )
                policies[fam + "_" + rule] = candidates[best]
            policies[fam + "_direct"] = dict(family=fam, scale=None)
        frozen[l] = dict(
            models=trained[-1][l], settings=policies, source=design["source"]
        )
    sig = freeze(folder / "frozen.json", frozen)
    print("LOCKED", m, sig, flush=True)
    for i in range(COUNT[m]):
        f = folder / "test" / f"{i:03d}.npz"
        if f.is_file():
            with np.load(f) as a:
                assert str(a["signature"]) == sig
            continue
        archive = dict(signature=sig, index=i)
        for l, r, seed, base, X in observations(m, False, i, params, voc, words):
            tmp = {}
            for name, c in frozen[l]["settings"].items():
                tmp[c["family"] + "_" + str(c["scale"])] = c
            bank = predict_all(X, base, seed, frozen[l]["models"], tmp, mask, words[0])
            for name, c in frozen[l]["settings"].items():
                key = (
                    c["family"]
                    + "_"
                    + str(c["scale"])
                    + "__"
                    + ("plain" if name.endswith("plain") else "word")
                )
                archive[l + "__" + name] = bank[key]
        archive.update(tokens=r["ids"], task=r["task"], item=r["item"])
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
    print("DONE", m, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
