"""Transfer the two noun slots to previously untrained animal names.
Learn one weight per list on training animals. Two full vocabulary projections
produce the two referents. There is no test lexicon at the input of that decoder.
"""

import numpy as np
import torch
import torch.nn.functional as F
from engine import SOURCE, read, save, tok_forms
from factor import prefixes, train_role
from sentences import gram
from make_sentence import NOUNS, VERBS
from roles import report


def score_nouns(e, X, labels, train, M):
    # Clue vectors are centered independently at the two clause boundaries.
    # Apply a common linear signal estimate across all nouns, with training
    # supervision limited to the twelve named training animals.
    # Keep BF16 prompt states on host. Only the much smaller set of training
    # inner products is needed to fit the coefficients. Stream the final pooling
    # so that GPU memory is bounded independently of corpus length.
    assert np.array_equal(train, np.arange(len(labels)))
    count = len(labels)
    center = X[:count].float().mean(0).to(e.device)

    def center_rows(rows):
        return rows.to(e.device, dtype=torch.float32) - center

    learn = torch.cat([center_rows(b) @ M.T for b in X[:count].split(12)])
    gold = F.one_hot(torch.tensor(labels, device=e.device), M.size(0)).float()
    z = learn.permute(0, 1, 3, 2).reshape(-1, X.size(-2))
    t = (gold - gold.mean(2, True)).flatten()
    gram = z.T @ z
    scale = 0.01 * gram.diag().mean()
    w = torch.linalg.solve(
        gram + scale * torch.eye(len(gram), device=e.device), z.T @ t
    )
    assert torch.isfinite(w).all()
    out = torch.cat(
        [torch.einsum("bpld,l->bpd", center_rows(b), w) for b in X.split(12)]
    )
    return out, w


def word_decoding(e, vec):
    # Cosine readout. No vocabulary restriction beyond the original nonsemantic mask.
    weight = e.m._lm_head.weight
    norm = torch.cat([part.float().norm(dim=1) for part in weight.split(4096)]).clamp(
        min=1e-8
    )
    ids = []
    for x in vec.split(32):
        y = F.normalize(x, dim=-1).to(weight.dtype)
        logit = (y @ weight.T).float() / norm
        ids.extend(
            logit.index_fill_(1, e.masks["general"], -torch.inf)
            .topk(10, dim=1)
            .indices.tolist()
        )
    decode = {j: e.tok.decode([j]).strip().lower() for row in ids for j in row}
    return [[decode[j] for j in row] for row in ids]


@torch.no_grad()
def open_test(e):
    folder = e.dest / "novel"
    if (folder / "metrics.json").is_file():
        return
    folder.mkdir(exist_ok=True)
    train = [r for r in read(SOURCE / "sentences.json") if r["split"] == "train"]
    test = read(SOURCE / "novel.json")
    assert {r["roles"][i] for r in test for i in [0, 2]}.isdisjoint(NOUNS)
    rows = train + test
    methods = ["J++", "Prefix"]
    labels = []
    actions = []
    for r in train:
        a, v, b = r["roles"]
        rev = int(r["id"][-1])
        inds = [list(NOUNS).index(t) for t in (a, b)]
        labels.append(inds[::-1] if rev else inds)
        actions.append([2 * rev - 1] + [int(x == v) for x in VERBS])
    # Only the activation collector sees test text. It never receives any answer.
    vec = {}
    for r in rows:
        for text in prefixes(r["prompt"]):
            if text in vec:
                continue
            J, h, c, _ = e.extract(e.encode(text))
            states = torch.stack([J, e.interaction(h, c)])
            vec[text] = e.m._final_norm(states.bfloat16()).cpu()
    mats = [[], []]
    for i, r in enumerate(rows):
        J, h, c, _ = e.extract(e.encode(r["prompt"]))
        for k, v in enumerate([J, e.interaction(h, c)]):
            mats[k].append(F.normalize(v.float(), dim=-1).bfloat16().cpu())
        if (i + 1) % 100 == 0:
            print("OPEN WORDS", i + 1)
    ids = []
    for w in NOUNS:
        v = e.tok(" " + w, add_special_tokens=False).input_ids
        ids.append(v[0] if len(v) == 1 else tok_forms(e.tok, w)[0])
    M = F.normalize(e.m._lm_head.weight[ids].float(), dim=-1)
    I = np.arange(len(train))
    metrics = {}
    for k, name in enumerate(methods):
        X = torch.stack(
            [torch.stack([vec[t][k] for t in prefixes(r["prompt"])]) for r in rows]
        )
        v, w = score_nouns(e, X, labels, I, M)
        pred = word_decoding(e, v[len(train) :].flatten(0, 1))
        G = gram(mats[k], e.device)
        action = train_role(G, I, np.asarray(actions))[len(train) :]
        output = []
        for i, r in enumerate(test):
            a, b = pred[2 * i : 2 * i + 2]
            if action[i, 0] > 0:
                a, b = b, a
            v = list(VERBS)[action[i, 1:].argmax()]
            output.append(
                dict(id=r["id"], words=[a[0], v, b[0]], subject10=a, object10=b)
            )
        stat = report(output, rows)["novel"]
        stat["both10"] = sum(
            r["roles"][0] in p["subject10"]
            and r["roles"][2] in p["object10"]
            and p["words"][1] == r["roles"][1]
            for p, r in zip(output, test)
        )
        stat["single_token_eligible"] = sum(
            all(tok_forms(e.tok, r["roles"][j]) for j in (0, 2)) for r in test
        )
        metrics[name] = stat
        save(
            folder / (name + ".json"), dict(coefficients=w.tolist(), predictions=output)
        )
        del X
        print("OPEN VOCAB", name, stat)
    save(folder / "metrics.json", metrics)
    if (
        not (e.dest / "lexical" / "started.json").exists()
        and not (e.dest / "lexical" / "metrics.json").exists()
    ):
        from lexical import run_lexical

        run_lexical(e)
