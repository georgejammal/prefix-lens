"""Batched upper-confidence-bound search over the visible prefix.
Each arm is a past token position. The reward is a function of the model's own
rankings and has no access to labels or task identity. Seven seeds plus 8 x 24
probes use 199 vocabulary projections. Never expand beyond the visible cutoff.
"""

import sys, time
import torch
import numpy as np
from collections import defaultdict
from proposals import order, context, select, LENSES
from methods import rms
from experiment import prep, views, hit_scores, summarize_scores
from competition import get_native
from novelty import diversify, distinct
from routes import fields
from source_data import FIT, COUNT, OUT, SAVE, raw, commit, freeze


def policies():
    return {
        "even": dict(reward="none", prior="equal"),
        "recency": dict(reward="none", prior="lag"),
        "native": dict(reward="none", prior="value"),
        "novelty": dict(reward="novel", prior="equal"),
        "recency_novel": dict(reward="novel", prior="lag"),
        "native_novel": dict(reward="novel", prior="value"),
        "native_overlap": dict(reward="agree", prior="value"),
        "recency_overlap": dict(reward="agree", prior="lag"),
        "native_balanced": dict(reward="balance", prior="value"),
        "recency_balanced": dict(reward="balance", prior="lag"),
        "native_single": dict(reward="novel", prior="value", single=True),
        "recency_single": dict(reward="novel", prior="lag", single=True),
        "value_route": dict(reward="novel", prior="value", route="value"),
        "cosine_route": dict(reward="novel", prior="lag", route="cosine"),
        "tight": dict(reward="novel", prior="lag", explore=0.18),
        "wide": dict(reward="novel", prior="lag", explore=1.5),
    }


def allocations(visits, payoff, prior, explore):
    # Batch plays use virtual visits to discourage duplicates before new returns arrive.
    virtual = visits.copy()
    mean = (payoff + 0.5) / (visits + 1)
    choice = []
    number = []
    for slot in range(24):
        score = mean + explore * prior * np.sqrt(
            np.log(virtual.sum() + 2) / (virtual + 1)
        )
        which = int(np.argmax(score))
        choice.append(which)
        number.append(int(virtual[which]))
        virtual[which] += 1
    return np.array(choice), np.array(number)


def requests(z, extra, config, decoder):
    T, L, D = z.shape
    current = z[-1]
    dev = z.device
    # Every position is eligible, including the first word. A flat component lets
    # weakly-attended positions compete even when one token absorbs most attention.
    P = T - 1
    val = fields(extra, None, None)["write"][:, :-1]
    value = (val / val.sum(1, keepdim=True).clamp_min(1e-12)).mean(0).cpu().numpy()
    prior = {"equal": np.ones(P), "lag": 1.0 / np.arange(P, 0, -1), "value": value}[
        config["prior"]
    ]
    prior = np.sqrt(0.4 + 0.6 * prior / prior.mean())
    visits = np.zeros(P, dtype=int)
    payoff = np.zeros(P)
    seeds = current[order(L)[:7]]
    init = diversify(seeds, decoder)[0]
    ids = [init]
    seen = np.zeros(len(decoder[0]), dtype=bool)
    seen[init[:, :10]] = True
    # Secondary reward measures whether a fresh proposal lifts words that
    # ranked close to the seed cutoff but did not enter the initial top ten.
    waiting = np.zeros_like(seen)
    waiting[init[:, 10:150]] = True
    waiting[seen] = False
    layers = torch.as_tensor(extra["layers"], device=dev) - 1
    trace = []
    for step in range(8):
        pos, k = allocations(visits, payoff, prior, config.get("explore", 0.6))
        # A low-discrepancy stream for each position. Repeated plays move deeper
        # or shallower rather than evaluating exactly the same probe again.
        u = (0.37 + pos * 0.41421356237 + k * 0.61803398875) % 1.0
        v = (0.83 + pos * 0.73205080757 + k * 0.41421356237) % 1.0
        i = ((L - 1) * (0.15 + 0.81 * u)).astype(int)
        j = i + 1 + ((L - i - 1) * v).astype(int)
        t = torch.as_tensor(pos, device=dev)
        old = torch.as_tensor(i, device=dev)
        source = z[t, old]
        route = config.get("route", "pair")
        if route == "value":
            alpha = val[:, t].T * (layers[None, :] > old[:, None])
            alpha = alpha / alpha.sum(1, keepdim=True).clamp_min(1e-12)
            ctx = alpha @ current[layers]
            j = layers[alpha.argmax(1)].cpu().numpy()
        elif route == "cosine":
            alpha = context(source, current, old, 0.05)
            ctx = alpha @ current
            j = alpha.argmax(1).cpu().numpy()
        else:
            ctx = current[torch.as_tensor(j, device=dev)]
        frac = np.take([0.0, 0.5, 0.3, 0.7], (k + pos) % 4)
        if config.get("single"):
            frac[:] = 0.0
        merged = rms(torch.lerp(source, ctx, z.new_tensor(frac[:, None])))
        output = diversify(merged, decoder)[0]
        ids.append(output)
        top = output[:, :10]
        novelty = (~seen[top]).mean(1)
        agree = waiting[top].mean(1)
        reward = {
            "none": np.full(len(pos), 0.5),
            "novel": novelty,
            "agree": agree,
            "balance": 0.5 * novelty + agree,
        }[config["reward"]]
        trace.append(np.stack([pos, i, j, frac, novelty, agree, reward], axis=1))
        np.add.at(payoff, pos, reward)
        np.add.at(visits, pos, 1)
        seen[top] = True
        waiting[top] = False
    ids = np.concatenate(ids)
    assert ids.shape == (199, 1000) and visits.sum() == 192
    keep = select(ids[:, :10])
    return dict(
        raw=ids[:, :10],
        selection=keep,
        plain=ids[keep, :10],
        unique=distinct(ids[keep], ids[keep]),
        trace=np.concatenate(trace).astype(np.float32),
    )


def instance(m, i, fit, params, specs):
    decoder, maps, bank = params
    x, r = raw(m, fit, i)
    extra = get_native(m, fit, i, r)
    archive = dict(index=i, task=r["task"], item=r["item"], tokens=r["ids"])
    for lens, z in views(x, maps).items():
        for k, c in specs[lens].items():
            for field, value in requests(z, extra, c, decoder).items():
                archive[lens + "__" + k + "__" + field] = value
    return archive, r["labels"] if fit else None


@torch.inference_mode()
def main(m, stage):
    plans = {l: policies() for l in LENSES}
    folder = OUT / m / stage
    sig = freeze(folder / "plan.json", plans)
    params = prep(m)
    scores = {l: defaultdict(list) for l in LENSES}
    start = time.time()
    for i in range(FIT[m]):
        dst = SAVE / stage / m / "fit" / f"{i:03d}.npz"
        if not dst.is_file():
            record, labels = instance(m, i, True, params, plans)
            commit(dst, dict(signature=sig, **record))
        else:
            _, r = raw(m, True, i)
            labels = r["labels"]
        with np.load(dst) as a:
            assert str(a["signature"]) == sig
            for l in LENSES:
                keys = [
                    name + "__" + rule
                    for name in plans[l]
                    for rule in ["plain", "unique"]
                ]
                ids = np.stack([a[l + "__" + name] for name in keys])
                rec = dict(
                    ids=ids, chosen=np.broadcast_to(np.arange(100), ids.shape[:2])
                )
                scores[l][str(a["task"])].append(hit_scores(rec, labels))
        if i % 10 == 0:
            print("fit", i, round(time.time() - start, 1), flush=True)
    feedback = {l: summarize_scores(scores[l], keys) for l in LENSES}
    commit(folder / "feedback.json", feedback)
    sol = {}
    for lens, d in feedback.items():
        chosen = {}
        for suffix in ("plain", "unique"):
            options = [
                k
                for k in d
                if k.endswith(suffix)
                and plans[lens][k.split("__")[0]]["reward"] != "none"
            ]
            key = max(options, key=lambda k: (d[k][-1], d[k][-2])).split("__")[0]
            cfg = plans[lens][key]
            chosen[key] = cfg
            chosen["control_" + key] = dict(cfg, reward="none")
        sol[lens] = chosen
    sig = freeze(folder / "frozen.json", sol)
    print("LOCKED", sig, sol, flush=True)
    for i in range(COUNT[m]):
        f = folder / "test" / f"{i:03d}.npz"
        if f.is_file():
            with np.load(f) as a:
                assert str(a["signature"]) == sig
            continue
        data, _ = instance(m, i, False, params, sol)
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
