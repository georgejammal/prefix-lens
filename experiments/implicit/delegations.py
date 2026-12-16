"""Open noun transfer to country-level events, never given a list of test countries.

Record three real prefix states per sentence. Inference pools the first and second
boundaries separately, then orders the referents using the last boundary. A direct
output-embedding control receives the two city token spans and the same role scores
as the Prefix arm. It needs no attention, city dictionary or country metadata.
"""

import re, time
import torch
import numpy as np
from torch.nn.functional import normalize
from engine import read, save, tok_forms, SOURCE, fingerprint
from sentences import gram
from factor import prefixes, train_role
from open_words import score_nouns, word_decoding
from make_delegations import FIT, CUES
from lexical import summary


def row_inputs(text):
    a, b = prefixes(text)
    # Matched surface control. Read city spans from prompt delimiters alone.
    cities = re.fullmatch(
        r"In a fictional exchange, the first delegation comes from (.+?)\. The second comes from (.+?)\.",
        b,
    )
    assert cities
    return (a, b), cities.groups()


def predict(e, x, act, rows):
    pred = word_decoding(e, x)
    out = []
    for i, r in enumerate(rows):
        a, b = pred[2 * i : 2 * i + 2]
        if act[i, 0] > 0:
            a, b = b, a
        v = list(CUES)[int(act[i, 1:].argmax())]
        out.append(
            dict(
                id=r["id"],
                reverse=bool(act[i, 0] > 0),
                subject10=a,
                object10=b,
                words=[a[0], v, b[0]],
            )
        )
    return out


@torch.no_grad()
def run_delegations(e):
    dst = e.dest / "delegations"
    dst.mkdir(exist_ok=True)
    if (dst / "metrics.json").is_file():
        return
    start = time.time()
    rows = read(SOURCE / "delegations.json")
    rows += read(SOURCE / "held.json")
    methods = ["J++", "Prefix", "final"]
    train = [r for r in rows if r["split"] == "train"]
    test = [r for r in rows if r["split"] != "train"]
    assert rows == train + test
    assert len(FIT) == 12 and len(train) == 264 and len(test) == 1168
    I = np.arange(len(train))
    W = e.m._lm_head.weight

    def prototype(s):
        seq = e.tok(" " + s, add_special_tokens=False).input_ids
        return normalize(W[seq].float().mean(0), dim=-1)

    known = torch.stack([prototype(x) for x in FIT])
    prior = normalize(known.mean(0), dim=-1)
    from prior import centered_prior

    shift = centered_prior(e, known, True)
    labels = []
    actions = []
    for r in train:
        a, v, b = r["roles"]
        rev = int(r["id"][-1])
        labels.append([FIT.index(w) for w in ((b, a) if rev else (a, b))])
        actions.append([2 * rev - 1] + [int(w == v) for w in CUES])

    def features(text):
        J, h, c, last = e.extract(e.encode(text))
        return J, e.interaction(h, c), last[None]

    texts = [row_inputs(r["prompt"]) for r in rows]
    table = {}
    for pair, cities in texts:
        for text in pair:
            if text not in table:
                table[text] = tuple(
                    e.m._final_norm(x.bfloat16()).cpu() for x in features(text)
                )
    print("COUNTRY CLUES", len(table))
    mats = [[], [], []]
    for i, r in enumerate(rows):
        for k, x in enumerate(features(r["prompt"])):
            mats[k].append(normalize(x.float(), dim=-1).bfloat16().cpu())
        if (i + 1) % 132 == 0:
            print("COUNTRY", i + 1, len(rows), round(time.time() - start, 1))

    def scoreable(r):
        ids = e.encode(r["prompt"])
        return all(
            set(tok_forms(e.tok, w)) - e.exclude - set(ids) for w in r["roles"][::2]
        )

    ok = {r["id"]: bool(scoreable(r)) for r in test}
    # Test labels are now available solely for computing the metrics. Top-1 and
    # top-ten use exact lowercase words and retain the complete test denominator.
    truth = [dict(r, roles=[w.lower() for w in r["roles"]]) for r in test]
    stats = {}

    def evaluate(method, x, act):
        pred = predict(e, x, act, test)
        save(dst / (method + ".json"), pred)
        stats[method] = summary(pred, truth, ok)
        print(
            "DELEGATIONS",
            method,
            [(p, t["sentence"], t["top10"]) for p, t in stats[method].items()],
        )

    for k, method in enumerate(methods):
        act = train_role(gram(mats[k], e.device), I, np.asarray(actions))[len(train) :]
        X = torch.stack(
            [torch.stack([table[t][k] for t in pair]) for pair, cities in texts]
        )
        H, w = score_nouns(e, X, labels, I, known)
        save(dst / (method + "-weights.json"), w.tolist())
        H = normalize(H[len(I) :].flatten(0, 1), dim=-1)
        del X
        evaluate(method, H, act)
        evaluate(method + "-prior", H + prior, act)
        evaluate(method + "-centered", H + 0.5 * shift, act)
        if method == "Prefix":
            word = torch.stack(
                [prototype(t) for pair, cities in texts[len(I) :] for t in cities]
            )
            # The same centroid weight as in the other prior arms.
            evaluate("city-embeddings", word + prior, act)
            evaluate("city-centered", word + 0.5 * shift, act)
    save(
        dst / "design.json",
        dict(sha256=fingerprint(SOURCE / "delegations.json"), readout_targets=FIT),
    )
    save(dst / "metrics.json", stats)
