"""Exploratory surface-form diversity. It changes the later ranking rule, not the grader.
Score input and output cosine cues once per visible token. No external lexical resource,
answer vocabulary, task label or item name is used to form prompts or proposals.
"""

import sys, time
from collections import defaultdict
import numpy as np
import torch
from tokenizers import Tokenizer
from source_data import FIT, COUNT, ROOT, REV, OUT, SAVE, raw, commit, freeze
from experiment import prep, views, backgrounds, hit_scores, summarize_scores
from competition import make_vectors, get_native
from lexical import vocab, auxiliaries, standard
from proposals import LENSES


def build_groups(m, n):
    tag = "Qwen--Qwen3.6-27B" if m == "qwen" else "allenai--Olmo-3-7B-Instruct"
    file = (
        ROOT / "hf/hub" / ("models--" + tag) / "snapshots" / REV[m] / "tokenizer.json"
    )
    tokenizer = Tokenizer.from_file(str(file))
    classes = {}
    group = np.arange(n, dtype=np.int32)
    for i in range(min(n, tokenizer.get_vocab_size())):
        token = tokenizer.decode([i], skip_special_tokens=False).strip().casefold()
        if token and "\ufffd" not in token:
            group[i] = classes.setdefault(token, i)
    return group


def retrieve(ids, groups, repeat=False):
    # Preserve all seven native lists. Resolve later ties by raw model rank.
    seen = np.zeros(len(groups), dtype=bool)
    out = []
    for j in range(100):
        rank = ids[j % len(ids)]
        if j < 7:
            take = rank[:10]
        else:
            take = []
            for w in rank:
                c = groups[w]
                if not seen[c]:
                    take.append(w)
                    seen[c] = True
                    if len(take) == 10:
                        break
        if len(take) < 10:
            raise RuntimeError("Insufficient shortlist for exact ranking")
        seen[groups[take]] = True
        out.append(take)
    return np.stack(out)


def ranked(x, mask, k=4096):
    # Exact sparse top-k with the benchmark tie break. Fail closed on exhaustion.
    x = x.index_fill(1, mask, -torch.inf)
    val, ix = x.topk(k + 1, dim=1)
    edge = val[:, k - 1] == val[:, k]
    if edge.any():
        ix[edge] = x[edge].argsort(dim=1, descending=True, stable=True)[:, : k + 1]
    ix = ix[:, :k].sort(1).values
    return (
        ix.gather(1, x.gather(1, ix).argsort(dim=1, descending=True, stable=True))
        .int()
        .cpu()
        .numpy()
    )


def plan():
    base = dict(lo=0.15, hi=0.94, skip=1, recent=2.0)
    # Predeclared transfer control, independent of the earlier model-specific winners.
    return {
        "seven": dict(family="cycle", seven=True),
        "current": dict(family="cycle", seven=False),
        "prefix": dict(family="grid", config=base),
        "single": dict(family="grid", config=base | dict(shares=[0.0])),
        "native": dict(family="native", config=dict(kind="native", base=base)),
    }


def rules():
    return {
        "uncued": ["none", 0.0],
        **{
            f"{s}_{v}": [s, v]
            for s in ["input", "output", "joint"]
            for v in [0.18, 0.6, 1.2]
        },
    }


def instance(m, i, fit, params, voc, groups, config):
    decoder, maps, bank = params
    W, g, mask = decoder
    x, r = raw(m, fit, i)
    extra = get_native(m, fit, i, r)
    cues = auxiliaries(voc, r["ids"], mask, extra)
    archive = dict(index=i, task=r["task"], item=r["item"], tokens=r["ids"])
    for l, z in views(x, maps).items():
        bg = backgrounds(z, bank[l], i if fit else None)
        for name, spec in config[l].items():
            source = spec["source"]
            v, tr = make_vectors(z, bg, extra, maps, l, source)
            scores = (v[:100] * g) @ W.T
            # Seven raw lists are charged once. If they are reused with an
            # affinity adjustment, the adjustment only reranks the cached scores.
            seed = ranked(scores[:7], mask)
            std = standard(scores)
            for k, (signal, amount) in spec["policies"].items():
                if signal == "none":
                    ix = ranked(scores, mask)
                else:
                    ix = ranked(std + amount * cues[signal], mask)
                cost = len(ix) + (0 if signal == "none" else 2 * len(r["ids"]))
                assert cost <= 200
                full = np.concatenate([seed, ix[np.arange(7, 100) % len(ix)]])
                for kind, group in groups.items():
                    key = l + "__" + name + "__" + k + "__" + kind
                    archive[key] = retrieve(full, group)
                archive[l + "__" + name + "__" + k + "__cost"] = cost
            archive[l + "__" + name + "__trace"] = tr[:100].cpu().numpy()
    return archive, r["labels"] if fit else None


@torch.inference_mode()
def main(m, stage):
    # Use one calibration schedule for scale selection. Test the same scale on every control.
    design = {
        l: {"prefix": dict(source=plan()["prefix"], policies=rules())} for l in LENSES
    }
    folder = OUT / m / stage
    sig = freeze(folder / "plan.json", design)
    params = prep(m)
    voc = vocab(m, params[0])
    groups = build_groups(m, len(params[0][0]))
    commit(folder / "groups.npz", dict(groups=groups))
    all_groups = {"word": groups, "id": np.arange(len(groups))}
    scores = {l: defaultdict(list) for l in LENSES}
    start = time.time()
    for i in range(FIT[m]):
        f = SAVE / stage / m / "fit" / f"{i:03d}.npz"
        if not f.exists():
            a, labels = instance(m, i, True, params, voc, all_groups, design)
            commit(f, dict(signature=sig, **a))
        else:
            _, r = raw(m, True, i)
            labels = r["labels"]
        with np.load(f) as a:
            assert str(a["signature"]) == sig
            for l in LENSES:
                keys = [k + "__" + g for k in rules() for g in all_groups]
                ids = np.stack([a[l + "__prefix__" + key] for key in keys])
                scores[l][str(a["task"])].append(
                    hit_scores(
                        dict(
                            ids=ids,
                            chosen=np.broadcast_to(np.arange(100), ids.shape[:2]),
                        ),
                        labels,
                    )
                )
        if i % 10 == 0:
            print("fit", i, round(time.time() - start, 1), flush=True)
    result = {l: summarize_scores(scores[l], keys) for l in LENSES}
    commit(folder / "feedback.json", result)
    sol = {}
    for l, d in result.items():
        winner = max(
            [k for k in d if k.endswith("__word") and not k.startswith("uncued")],
            key=lambda k: (d[k][-1], d[k][-2]),
        ).split("__")[0]
        selected = {k: rules()[k] for k in ["uncued", winner]}
        sol[l] = {
            name: dict(source=src, policies=selected) for name, src in plan().items()
        }
    sig = freeze(folder / "frozen.json", sol)
    print("LOCKED", sig, "elapsed", time.time() - start, flush=True)
    for i in range(COUNT[m]):
        f = folder / "test" / f"{i:03d}.npz"
        if f.is_file():
            with np.load(f) as a:
                assert str(a["signature"]) == sig
            continue
        a, _ = instance(m, i, False, params, voc, all_groups, sol)
        commit(f, dict(signature=sig, **a))
        if i % 25 == 0:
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
