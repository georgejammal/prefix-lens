"""Read two referents where each clue finishes and assign semantic roles downstream.
The scores for the entity slots use a fixed training vocabulary of animal names.
No target, cue identity or partner prompt is required at inference time.
"""

import time
import numpy as np
from engine import SOURCE, torch, save, read, tok_forms, fingerprint
from roles import report, centered
from sentences import gram
from torch.nn.functional import normalize
from make_sentence import NOUNS, VERBS


def prefixes(text):
    # The last three sentences of each vignette always give two descriptions
    # followed by an action. Truncate at a period, before any role cue appears.
    tokens = text.strip().split(". ")
    assert len(tokens) in (3, 4)
    return [". ".join(tokens[:k]) + "." for k in (-2, -1)]


def slot_logits(e, vocab, J, z):
    # Compute only selected unembedding rows. No full vocabulary materialization.
    ids = [sorted(set(tok_forms(e.tok, w)) - e.exclude) for w in vocab]
    assert all(ids)
    ix = sum(ids, [])
    vals = e.m._final_norm(torch.cat((J, z)).to(e.m._lm_head.weight.dtype))
    x = (vals @ e.m._lm_head.weight[ix].T).float()
    if e.m._logit_softcap:
        cap = e.m._logit_softcap
        x = cap * torch.tanh(x / cap)
    return (
        torch.stack([v.amax(-1) for v in x.split(list(map(len, ids)), dim=1)], 1)
        .reshape(2, e.n, len(vocab))
        .cpu()
    )


def signed_scores(X, gold, fit, mode):
    # Shape [prompts, lists, candidate words]. Center each candidate against
    # the calibration prompts. Estimate one reliability weight for each list.
    z = (X - X[fit].mean(0)) / (X[fit].std(0) + 1e-4)
    if mode == "uniform":
        return z.mean(1)
    mask = (np.asarray(gold)[:, None] == np.arange(X.shape[-1])[None, :])[:, None, :]
    w = (z[fit] * mask).sum(2).mean(0).clip(min=0)
    return np.einsum("nlw,l->nw", z, w / (w.sum() + 1e-12))


def train_role(K, I, y):
    # K linear ridge regression, trained only on the original training clips.
    A = centered(K, I)
    return A[:, I] @ np.linalg.solve(A[np.ix_(I, I)] + np.eye(len(I)) * 0.03, y)


def assignments(rows, cues, kv, folder):
    # Only infer the label order of the TRAINING rows from their annotations.
    I = np.where([r["split"] == "train" for r in rows])[0]
    assert len(I) == 432
    itrain = [rows[i] for i in I]
    y = np.array([int(r["id"].split("-")[-1]) for r in itrain])
    nouns = list(NOUNS)
    verbs = list(VERBS)
    gold_A = np.array([nouns.index(r["roles"][2 * k]) for k, r in zip(y, itrain)])
    gold_B = np.array([nouns.index(r["roles"][2 - 2 * k]) for k, r in zip(y, itrain)])
    verb = np.array([verbs.index(r["roles"][1]) for r in itrain])
    train_labels = np.column_stack((y * 2 - 1, np.eye(len(verbs))[verb]))
    tests = np.where([r["split"] != "train" for r in rows])[0]
    metrics = {}
    for slot, method in enumerate(["J++", "Prefix"]):
        F = train_role(kv[method], I, train_labels)
        for mode in ["calibrated", "uniform"]:
            a = signed_scores(cues[:, 0, slot], gold_A, I, mode)
            b = signed_scores(cues[:, 1, slot], gold_B, I, mode)
            pred = []
            for t in tests:
                # Constrained decode of two distinct animals from all ordered pairs.
                table = a[t, :, None] + b[t, None, :]
                np.fill_diagonal(table, -np.inf)
                l, r = map(int, np.unravel_index(table.argmax(), table.shape))
                reverse = bool(F[t, 0] > 0)
                s, o = (r, l) if reverse else (l, r)
                words = [nouns[s], verbs[int(F[t, 1:].argmax())], nouns[o]]
                pred.append(
                    dict(
                        id=rows[t]["id"],
                        words=words,
                        left=nouns[l],
                        right=nouns[r],
                        reverse=reverse,
                        sentence=f"The {words[0]} will {words[1]} the {words[2]}.",
                    )
                )
            name = method + "-" + mode
            save(folder / (name + ".json"), pred)
            stats = report(pred, rows)
            for split, z in stats.items():
                group = [
                    (r, x)
                    for r, x in zip([rows[i] for i in tests], pred)
                    if r["split"] == split
                ]
                z.update(
                    role=sum(int(r["id"][-1]) == int(x["reverse"]) for r, x in group),
                    both_nouns=sum(
                        {r["roles"][0], r["roles"][2]} == {x["left"], x["right"]}
                        for r, x in group
                    ),
                )
            metrics[name] = stats
            print(
                "FACTOR",
                name,
                {s: (m["sentence"], m["both"]) for s, m in stats.items()},
            )
    save(folder / "metrics.json", metrics)


@torch.no_grad()
def run_factor(e):
    folder = e.dest / "factor"
    folder.mkdir(exist_ok=True)
    source = read(SOURCE / "sentences.json")
    transfer = read(SOURCE / "transfer.json")
    rows = source + transfer
    save(
        folder / "design.json",
        dict(
            n=len(rows),
            nouns=list(NOUNS),
            verbs=list(VERBS),
            files={
                s: fingerprint(SOURCE / s)
                for s in ["sentences.json", "transfer.json", "hops.json"]
            },
        ),
    )
    print("FACTOR START", len(rows))
    if (folder / "factor.npz").is_file():
        d = np.load(folder / "factor.npz")
        return assignments(rows, d["cues"], d, folder)
    branches = {}
    texts = [prefixes(r["prompt"]) for r in rows]
    for j, text in enumerate(dict.fromkeys(t for pair in texts for t in pair)):
        J, h, c, _ = e.extract(e.encode(text))
        z = e.interaction(h, c)
        branches[text] = slot_logits(e, list(NOUNS), J, z)
        if (j + 1) % 100 == 0:
            print("DESCRIPTIONS", j + 1)
    cues = torch.stack(
        [torch.stack([branches[x] for x in pair]) for pair in texts]
    ).numpy()
    # We need similarities to the training inputs, not access to their labels at inference.
    # Cache the representations before fitting anything, including the scalar role model.
    mats = {"J++": [], "Prefix": []}
    t = time.time()
    for i, r in enumerate(rows):
        J, h, c, _ = e.extract(e.encode(r["prompt"]))
        z = e.interaction(h, c)
        for k, v in [("J++", J), ("Prefix", z)]:
            mats[k].append(normalize(v.float(), dim=-1).bfloat16().cpu())
        if (i + 1) % 200 == 0:
            print("FACTOR FEATURES", i + 1, round(time.time() - t, 1))
    K = {k: gram(v, e.device) for k, v in mats.items()}
    with (folder / "factor.tmp").open("wb") as f:
        np.savez_compressed(f, cues=cues, **K)
    (folder / "factor.tmp").replace(folder / "factor.npz")
    assignments(rows, cues, K, folder)
    from cross_donor import cross

    cross(e)
