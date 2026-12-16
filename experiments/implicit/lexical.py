"""Closed predicate, open argument probes with an explicit noun-class prior.

Use a frozen list-weight estimator and compare two ways to read clues. "Prefix"
keeps the preceding text. "Isolated" presents each clue alone in the same frame.
This latter control costs extra forwards and is not an online readout. Each score
is a cosine query against the full output matrix. We test an optional unit prior
toward the mean of only the 12 training noun embeddings. No test-name list.
"""

import re
import torch
import numpy as np
from torch.nn.functional import normalize
from engine import read, save, SOURCE, tok_forms, fingerprint
from make_sentence import NOUNS, VERBS
from factor import prefixes, train_role
from sentences import gram
from roles import report
from open_words import score_nouns, word_decoding


def split_clues(text):
    prompt = prefixes(text)
    match = re.fullmatch(
        r"In this fable, the first animal (.+?)\. The second animal (.+?)\.", prompt[1]
    )
    assert match
    alone = ["In this fable, the first animal " + a + "." for a in match.groups()]
    assert alone[0] == prompt[0]
    return dict(context=prompt, isolated=alone)


def predictions(P, actions, rows):
    result = []
    for i, (r, act) in enumerate(zip(rows, actions, strict=True)):
        a, b = P[2 * i : 2 * i + 2]
        if act[0] > 0:
            a, b = b, a
        v = list(VERBS)[act[1:].argmax()]
        result.append(
            dict(
                id=r["id"],
                words=[a[0], v, b[0]],
                subject10=a,
                object10=b,
                reverse=bool(act[0] > 0),
            )
        )
    return result


def summary(pred, rows, token_ok):
    info = report(pred, rows)
    for part, m in info.items():
        subset = [(p, t) for p, t in zip(pred, rows, strict=True) if t["split"] == part]
        m.update(
            role=sum(int(p["reverse"]) == int(r["id"][-1]) for p, r in subset),
            eligible=sum(token_ok[r["id"]] for _, r in subset),
            top10=sum(
                r["roles"][0] in p["subject10"]
                and r["roles"][2] in p["object10"]
                and r["roles"][1] == p["words"][1]
                for p, r in subset
            ),
        )
    return info


@torch.no_grad()
def run_lexical(e):
    dst = e.dest / "lexical"
    if (dst / "metrics.json").exists():
        return
    dst.mkdir(exist_ok=True)
    save(dst / "started.json", dict(model=e.kind))
    train = [r for r in read(SOURCE / "sentences.json") if r["split"] == "train"]
    test = read(SOURCE / "novel.json") + read(SOURCE / "reserve.json")
    assert len(train) == 432 and len(test) == 528
    assert not {w for r in test for w in r["roles"][::2]} & set(NOUNS)
    d = train + test
    methods = ["J++", "Prefix", "final"]
    I = np.arange(len(train))
    actions = []
    labels = []
    for r in train:
        a, v, b = r["roles"]
        rev = int(r["id"][-1])
        ids = [list(NOUNS).index(t) for t in (a, b)]
        labels.append(ids[::-1] if rev else ids)
        actions.append([2 * rev - 1] + [int(x == v) for x in VERBS])
    ok = {
        r["id"]: all(set(tok_forms(e.tok, w)) - e.exclude for w in r["roles"][::2])
        for r in test
    }
    idx = []
    for name in NOUNS:
        tokens = e.tok(" " + name, add_special_tokens=False).input_ids
        forms = sorted(set(tok_forms(e.tok, name)) - e.exclude)
        if not forms:
            print("TRAIN NOUN SPLIT", name)
            return
        idx.append(tokens[0] if len(tokens) == 1 and tokens[0] in forms else forms[0])
    E = normalize(e.m._lm_head.weight[idx].float(), dim=-1)
    prior = normalize(E.mean(0), dim=-1)
    from prior import centered_prior

    shift = centered_prior(e, E, False)

    def collect(text):
        J, h, c, last = e.extract(e.encode(text))
        return (J, e.interaction(h, c), last[None])

    texts = [split_clues(r["prompt"]) for r in d]
    pool = {}
    for view in texts:
        for key in view:
            for text in view[key]:
                if text not in pool:
                    pool[text] = tuple(
                        e.m._final_norm(x.bfloat16()).cpu() for x in collect(text)
                    )
    print("LEXICAL", len(pool), "clues")
    mats = [[], [], []]
    for i, r in enumerate(d):
        for k, x in enumerate(collect(r["prompt"])):
            mats[k].append(normalize(x.float(), dim=-1).bfloat16().cpu())
        if (i + 1) % 100 == 0:
            print("LEXICAL", i + 1, len(d))
    metrics = {}
    for k, method in enumerate(methods):
        act = train_role(gram(mats[k], e.device), I, np.asarray(actions))[len(I) :]
        for mode in ["context", "isolated"]:
            X = torch.stack([torch.stack([pool[t][k] for t in u[mode]]) for u in texts])
            H, w = score_nouns(e, X, labels, I, E)
            H = normalize(H[len(I) :].flatten(0, 1), dim=1)
            del X
            for weight, offset in [(0, 0), (1, prior), ("centered", 0.5 * shift)]:
                key = f"{method}-{mode}-{weight}"
                out = word_decoding(e, H + offset)
                pred = predictions(out, act, test)
                metrics[key] = summary(pred, test, ok)
                save(
                    dst / (key + ".json"),
                    dict(coefficients=w.tolist(), predictions=pred),
                )
                print(
                    "WORDS",
                    key,
                    [(p, t["sentence"], t["top10"]) for p, t in metrics[key].items()],
                )
    save(
        dst / "design.json",
        dict(reserve=fingerprint(SOURCE / "reserve.json"), train_noun_ids=idx),
    )
    save(dst / "metrics.json", metrics)
    from role_patch import run_roleswap

    run_roleswap(e)
