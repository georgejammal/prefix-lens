"""Exploratory context prior with one additional vocabulary projection per method.
The same fitted prior is held fixed when comparing current-only and prefix proposals.
"""

import sys, time
from collections import defaultdict
import numpy as np
import torch
from torch.nn import functional as F
from source_data import FIT, COUNT, OUT, SAVE, raw, commit, freeze
from proposals import LENSES, backgrounds
from experiment import prep, views, hit_scores, summarize_scores
from competition import make_vectors, get_native
from lexical import vocab, standard
from surface import retrieve, ranked, plan as schedules, build_groups


def prior(source, ids, weights):
    # A single dot-product query in the frozen embedding table, after mean
    # centering and row normalization. Subtract each input word's self similarity.
    table, mean, norm = source
    unit = F.normalize(table[ids].float() - mean, dim=-1)
    direction = (weights @ unit)[None]
    score = (
        (direction.to(table.dtype) @ table.T).float() - (direction @ mean)[:, None]
    ) / norm
    # Multiple instances of the same word may occur at different positions.
    score[0].scatter_add_(0, ids, -weights)
    return standard(score)


def context(vocab, ids, mask, e, df, idx, used=None):
    keep = ~torch.isin(ids, mask)
    if not keep.any():
        keep.fill_(True)
    mass = e["write"].float().norm(dim=-1)
    impact = (mass / mass.sum(1, keepdim=True).clamp_min(1e-12)).mean(0).sqrt()
    frequency = df[ids] - int(idx is not None)
    # Use a corpus-level estimate based on calibration prefixes only.
    idf = (1 + frequency.clamp_min(0)).rsqrt()
    weights = {
        "uniform": torch.ones_like(impact),
        "idf": idf,
        "value": impact,
        "hybrid": idf * impact,
        "recent": torch.arange(len(ids), 0, -1, device=ids.device).float().rsqrt(),
    }
    bank = {}
    for mode, w in weights.items():
        w = w * keep
        w = w / w.sum().clamp_min(1e-8)
        for kind, rows in zip(["input", "output"], vocab, strict=True):
            if used is None or kind + "_" + mode in used:
                bank[kind + "_" + mode] = prior(rows, ids, w)
    return bank


def stage1():
    return {
        f"{kind}_{a}": dict(signal=kind + "_uniform", amount=a, profile="fixed")
        for kind in ["input", "output"]
        for a in [0.08, 0.18, 0.35, 0.6, 0.9, 1.2, 1.5, 1.9, 2.5, 3.5]
    }


def stage2(scores):
    initial = stage1()
    top = max(initial, key=lambda k: (scores[k][-1], scores[k][-2]))
    signal = initial[top]["signal"].split("_")[0]
    scale = initial[top]["amount"]
    choices = {"fixed": initial[top]}
    for mode in ("uniform", "idf", "value", "hybrid", "recent"):
        for profile in ("fixed", "vary", "split"):
            if (mode, profile) == ("uniform", "fixed"):
                continue
            choices[mode + "_" + profile] = dict(
                signal=signal + "_" + mode, amount=scale, profile=profile
            )
    return choices


def forecast(raw, cues, rule, groups):
    ids = ranked(raw[:7], groups[1])
    a = rule["amount"]
    prior_logits = cues[rule["signal"]]
    n = len(raw)
    # Every policy below has at most 100 hidden projections and one lexical query.
    start = torch.arange(7, 100, device=raw.device)
    scores = standard(raw)[start % n]
    if rule["profile"] == "vary":
        a = a * (0.2 + 1.6 * ((start * 0.61803398875) % 1.0))[:, None]
    if rule["profile"] == "split":
        a = a * torch.where(start % 3 == 0, 0.0, 1.25)[:, None]
    x = scores + a * prior_logits
    tails = ranked(x, groups[1])
    return retrieve(np.concatenate((ids, tails)), groups[0])


def prepare_df(m, N):
    df = torch.zeros(N, dtype=torch.float32)
    for i in range(FIT[m]):
        _, r = raw(m, True, i)
        df[torch.as_tensor(r["ids"]).unique()] += 1
    return df.cuda()


def collect(m, fit, i, params, voc, groups, df, plans):
    decoder, maps, b = params
    W, gain, mask = decoder
    x, r = raw(m, fit, i)
    e = get_native(m, fit, i, r)
    controls = context(
        voc,
        torch.as_tensor(r["ids"], device=W.device),
        mask,
        e,
        df,
        i if fit else None,
        {
            cfg["signal"]
            for branch in plans.values()
            for choices in branch.values()
            for cfg in choices.values()
        },
    )
    archive = dict(index=i, item=r["item"], task=r["task"], tokens=r["ids"])
    for l, z in views(x, maps).items():
        bg = backgrounds(z, b[l], i if fit else None)
        for name, settings in plans[l].items():
            if name == "cue_only":
                rule = settings["winner"]
                cue = controls[rule["signal"]]
                seed = ranked(
                    (z[-1, [j * ((z.size(1) + 1) // 8) for j in range(1, 8)]] * gain)
                    @ W.T,
                    mask,
                )
                solely = ranked(cue, mask)
                archive[l + "__cue_only__winner"] = retrieve(
                    np.concatenate([seed, np.repeat(solely, 93, axis=0)]), groups
                )
                continue
            v, t = make_vectors(z, bg, e, maps, l, schedules()[name])
            raw_logits = (v[:100] * gain) @ W.T
            for key, cfg in settings.items():
                archive[l + "__" + name + "__" + key] = forecast(
                    raw_logits, controls, cfg, (groups, mask)
                )
    return archive, r["labels"] if fit else None


def screen(m, stage, round_id, params, voc, groups, df, plans):
    dst = OUT / m / stage
    sig = freeze(dst / f"round{round_id}-plan.json", plans)
    stats = {l: defaultdict(list) for l in LENSES}
    start = time.time()
    for i in range(FIT[m]):
        f = SAVE / stage / m / f"fit-{round_id}" / f"{i:03d}.npz"
        if not f.is_file():
            a, y = collect(m, True, i, params, voc, groups, df, plans)
            commit(f, dict(signature=sig, **a))
        else:
            _, r = raw(m, True, i)
            y = r["labels"]
        with np.load(f) as a:
            assert str(a["signature"]) == sig
            for l in LENSES:
                ids = np.stack(
                    [a[l + "__prefix__" + key] for key in plans[l]["prefix"]]
                )
                stats[l][str(a["task"])].append(
                    hit_scores(
                        dict(
                            ids=ids,
                            chosen=np.broadcast_to(np.arange(100), ids.shape[:2]),
                        ),
                        y,
                    )
                )
        if i % 20 == 0:
            print("round", round_id, i, round(time.time() - start, 1), flush=True)
    result = {l: summarize_scores(stats[l], plans[l]["prefix"]) for l in LENSES}
    commit(dst / f"round{round_id}-feedback.json", result)
    return result


@torch.inference_mode()
def main(m, stage):
    folder = OUT / m / stage
    params = prep(m)
    voc = vocab(m, params[0])
    df = prepare_df(m, len(params[0][0]))
    groups = build_groups(m, len(df))
    commit(folder / "groups.npz", dict(groups=groups, df=df.cpu().numpy()))
    first = {l: {"prefix": stage1()} for l in LENSES}
    result = screen(m, stage, 1, params, voc, groups, df, first)
    second = {l: {"prefix": stage2(result[l])} for l in LENSES}
    feedback = screen(m, stage, 2, params, voc, groups, df, second)
    sol = {}
    for l in LENSES:
        key = max(feedback[l], key=lambda k: (feedback[l][k][-1], feedback[l][k][-2]))
        cfg = second[l]["prefix"][key]
        sol[l] = {name: {"winner": cfg} for name in [*schedules(), "cue_only"]}
    sig = freeze(folder / "frozen.json", sol)
    print("LOCKED", sig, sol, flush=True)
    start = time.time()
    for i in range(COUNT[m]):
        f = folder / "test" / f"{i:03d}.npz"
        if f.is_file():
            with np.load(f) as a:
                assert str(a["signature"]) == sig
            continue
        out, _ = collect(m, False, i, params, voc, groups, df, sol)
        commit(f, dict(signature=sig, **out))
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
