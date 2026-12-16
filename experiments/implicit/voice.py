"""Adversarial test of role binding with two different syntactic subjects.

The label-free geometry control subtracts the part of the second noun vector
parallel to the first. A separate closed-country control scores all 252 country
names, using a mean output embedding for a multi-token name. It never looks up
the location of a city. All three readers see identical inputs and targets.
"""

import sys, time
import numpy as np
import torch
from torch.nn.functional import normalize
from engine import Engine, SOURCE, read, save, staged_dispatch, fingerprint
from factor import prefixes, train_role
from make_voice import passive_train
from make_delegations import CUES, FIT
from open_words import score_nouns, word_decoding
from sentences import gram
from roles import text_gram


def role_decisions(kernel, train):
    # Both classifiers predict the same four verbs and a binary order label.
    labels = np.array(
        [
            [2 * int(r["id"][-1]) - 1] + [int(r["roles"][1] == v) for v in CUES]
            for r in train
        ]
    )
    out = {}
    for name, n in [("active", 264), ("mixed", 528)]:
        raw = train_role(kernel, np.arange(n), labels[:n])[len(train) :]
        out[name] = [[bool(r[0] > 0), list(CUES)[int(np.argmax(r[1:]))]] for r in raw]
    return out


def isolate(x):
    # Gram-Schmidt on two unit vectors. The first representation is unchanged.
    a, b = x.unbind(1)
    return torch.stack(
        (a, normalize(b - a * (a * b).sum(-1, keepdim=True), dim=-1)), dim=1
    )


@torch.no_grad()
def run_voice(e):
    dst = e.dest / "voice"
    if (dst / "done.json").exists():
        return
    tick = time.time()
    train = [r for r in read(SOURCE / "delegations.json") if r["split"] == "train"]
    assert len(train) == 264
    fit = train + passive_train(train)
    # Drop evaluation metadata before any feature extraction or prediction.
    test = [dict(id=r["id"], prompt=r["prompt"]) for r in read(SOURCE / "voice.json")]
    assert len(test) == 792
    records = fit + test
    names = ["J++", "Prefix", "final"]
    bank = {}
    mats = [[], [], []]

    def states(text):
        J, h, c, last = e.extract(e.encode(text))
        return J, e.interaction(h, c), last[None]

    for r in train + test:
        for p in prefixes(r["prompt"]):
            if p not in bank:
                bank[p] = tuple(e.m._final_norm(z.bfloat16()).cpu() for z in states(p))
    print("VOICE CLUES", len(bank), round(time.time() - tick, 1))
    for i, r in enumerate(records):
        for k, x in enumerate(states(r["prompt"])):
            mats[k].append(normalize(x.float(), dim=-1).bfloat16().cpu())
        if (i + 1) % 132 == 0:
            print("VOICE", i + 1, len(records), round(time.time() - tick, 1))
    W = e.m._lm_head.weight

    def prototype(s):
        ids = e.tok(" " + s, add_special_tokens=False).input_ids
        return normalize(W[ids].float().mean(0), dim=0)

    known = torch.stack([prototype(s) for s in FIT])
    pool = list(read(SOURCE / "countries.json").values())
    assert len(pool) == 252
    candidates = torch.stack([prototype(s) for s in pool])
    labels = []
    for r in train:
        first, _, last = r["roles"][:: 1 - 2 * int(r["id"][-1])]
        labels.append([FIT.index(first), FIT.index(last)])
    for k, method in enumerate(names):
        preds = role_decisions(gram(mats[k], e.device), fit)
        X = torch.stack(
            [
                torch.stack([bank[p][k] for p in prefixes(r["prompt"])])
                for r in train + test
            ]
        )
        nouns, w = score_nouns(e, X, labels, np.arange(len(train)), known)
        del X
        x = normalize(nouns[len(train) :], dim=-1)
        outputs = {}
        for key, h in [("standard", x), ("orthogonal", isolate(x))]:
            top = word_decoding(e, h.flatten(0, 1))
            # The top two per slot suffice to find the best *distinct* pair.
            val, ix = (h @ candidates.T).topk(2, dim=2)
            val = val.tolist()
            ix = ix.tolist()
            rows = []
            for i, t in enumerate(test):
                _, s, o = max(
                    (val[i][0][a] + val[i][1][b], ix[i][0][a], ix[i][1][b])
                    for a in [0, 1]
                    for b in [0, 1]
                    if ix[i][0][a] != ix[i][1][b]
                )
                rows.append(
                    dict(
                        id=t["id"],
                        first=top[2 * i],
                        second=top[2 * i + 1],
                        closed=[pool[s].lower(), pool[o].lower()],
                    )
                )
            outputs[key] = rows
        save(
            dst / (method + ".json"),
            dict(weights=w.tolist(), verbs=preds, slots=outputs),
        )
    save(dst / "text.json", role_decisions(text_gram(records, 3), fit))
    save(
        dst / "done.json",
        dict(
            test=fingerprint(SOURCE / "voice.json"),
            n=len(test),
            time=time.time() - tick,
        ),
    )
    print("COMPLETED VOICE", len(test), round(time.time() - tick, 1))


if __name__ == "__main__":
    if "--volta" in sys.argv:
        from volta import setup

        setup()
    e = Engine(sys.argv[1])
    with staged_dispatch():
        run_voice(e)
