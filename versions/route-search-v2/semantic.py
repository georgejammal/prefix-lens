"""Study a normalized output head and a second, semantic retrieval step.
Select on the original fitting prompts only. Store raw and no-repeat scores separately.
"""

import sys
import numpy as np
import torch
from torch.nn import functional as F
from competition import run, plans as proposal_plans, make_vectors
from proposals import LENSES, select
from novelty import distinct


def plans(m):
    bases = proposal_plans(m)
    variants = {
        "original": dict(kind="baseline"),
        "cosine": dict(kind="scale", power=1.0),
        "partial_cos": dict(kind="scale", power=0.5),
        "amplify_norm": dict(kind="scale", power=-0.5),
        "contrast": dict(kind="contrast", amount=0.5),
        "soft_contrast": dict(kind="contrast", amount=0.25),
        "common": dict(kind="contrast", amount=-0.25),
        "rescale": dict(kind="standardize", power=0.5),
        "agreement": dict(kind="agreement", amount=0.25),
        "query": dict(kind="visible", amount=0.08),
        "query_strong": dict(kind="visible", amount=0.18),
        "ignore_source": dict(kind="visible", amount=-0.08),
        "clues": dict(kind="clues", amount=0.15),
        "clues_strong": dict(kind="clues", amount=0.3),
        "topic": dict(kind="topic", amount=0.12),
        "neighbors": dict(kind="neighbors", amount=0.1),
        "neighbors_strong": dict(kind="neighbors", amount=0.25),
        "neighbors_only": dict(kind="neighbors", amount=1.0),
        "subtract_predictions": dict(kind="neighbors", amount=-0.15),
    }
    return {l: dict(source=bases[l]["recent"], policies=variants) for l in LENSES}


def top(scores, mask):
    scores = scores.index_fill(1, mask, -torch.inf)
    val, idx = scores.topk(1001, dim=1)
    edge = val[:, 999] == val[:, 1000]
    if edge.any():
        idx[edge] = scores[edge].argsort(dim=1, descending=True, stable=True)[:, :1001]
    idx = idx[:, :1000].sort(1).values
    val = scores.gather(1, idx)
    return idx.gather(1, val.argsort(dim=1, descending=True, stable=True)).int()


def normalize(x):
    return F.normalize(x, dim=-1)


def initialize(v, trace, decoder, visible):
    W, g, mask = decoder
    hidden = v * g
    score = hidden @ W.T
    ids = top(score, mask)
    seen = torch.tensor(visible, device=v.device)
    norm = W.norm(dim=1).clamp_min(1e-6)
    return dict(
        raw=score,
        head=W,
        norm=norm,
        hidden=hidden,
        ids=ids,
        seen=seen,
        trace=trace,
        mask=mask,
    )


def refine(data, c):
    x, W, norm, h, ids, seen, tr, mask = [
        data[k]
        for k in ("raw", "head", "norm", "hidden", "ids", "seen", "trace", "mask")
    ]
    kind = c["kind"]
    if kind == "baseline":
        return ids
    if kind == "scale":
        scores = x / norm.pow(c["power"])
    elif kind == "contrast":
        scores = x - c["amount"] * x.mean(0)
    elif kind == "standardize":
        scores = (x - 0.5 * x.mean(0)) / x.std(0, unbiased=False).clamp_min(0.1).pow(
            c["power"]
        )
    elif kind == "agreement":
        # Positive, standardized evidence at other states, with a bounded contribution.
        batch = (x - x.mean(1, keepdim=True)) / x.std(1, keepdim=True).clamp_min(0.01)
        scores = batch + c["amount"] * batch.clamp(0, 10).amax(0)
    else:
        clue = normalize(W[seen])
        if kind == "visible":
            words = clue[tr[:, 1].long()]
        elif kind == "clues":
            weights = (normalize(h) @ clue.T / 0.025).softmax(1)
            words = normalize(weights @ clue)
        elif kind == "topic":
            words = normalize(clue.mean(0, keepdim=True))
        elif kind == "neighbors":
            predicted = ids[:, :24].long()
            # Omit the actual prompt words only from this summary, never from grading.
            relevant = ~torch.isin(predicted, seen)
            words = normalize((normalize(W[predicted]) * relevant[:, :, None]).sum(1))
        else:
            raise ValueError(kind)
        revised = (1 - abs(c["amount"])) * normalize(h) + c["amount"] * words
        scores = revised @ W.T
    # The first seven rows are always the identical raw vocabulary rankings.
    return torch.cat([ids[:7], top(scores[7:], mask)])


def provider(z, bg, e, maps, lens, spec, decoder, visible):
    v, tr = make_vectors(z, bg, e, maps, lens, spec["source"])
    data = initialize(v[:100], tr[:100], decoder, visible)
    result = {}
    first = np.arange(100)
    for k, c in spec["policies"].items():
        ids = refine(data, c).cpu().numpy()
        result[k + "__plain"] = (ids[:, :10], first)
        result[k + "__unique"] = (distinct(ids, ids), first)
        if k != "original":
            # This union is always produced inside a single algorithm with <=200 rows.
            paired = np.concatenate([data["ids"][:, :10].cpu().numpy(), ids[7:, :10]])
            take = select(paired)
            result[k + "__both"] = (paired[take], take)
    return result


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], plans(sys.argv[1]), provider)
