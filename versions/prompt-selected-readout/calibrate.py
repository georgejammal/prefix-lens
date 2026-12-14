"""Measure the single-list top-10 reward on the 80 original fitting prompts."""

import json
from itertools import combinations

import numpy as np
import pandas as pd
import torch
from depth_common import ROOT, make_decoder
from depth_score import get_vectors

DEST = ROOT / "results/prompt-selected-v1"
PAIRS = [(a, b) for a, b in combinations(range(63), 2) if b - a >= 2]


def exact_hits(scores, owners, variants):
    # A single vocabulary list, ordered by descending score, then ascending ID.
    cutoff = scores.topk(10, dim=-1).values
    kth = cutoff[..., -1][:, owners]
    values = scores[:, owners[:, None], variants]
    best = values.max(-1).values
    hits = best > kth
    row, target = (best == kth).nonzero(as_tuple=True)
    if row.numel():
        token = (
            variants[target]
            .masked_fill(
                values[row, target] != best[row, target, None], scores.size(-1)
            )
            .min(-1)
            .values
        )
        thresholds = kth[row, target]
        words = torch.arange(scores.size(-1), device=scores.device)
        for start in range(0, len(row), 128):
            use = slice(start, start + 128)
            tied_before = (
                (scores[row[use], owners[target[use]]] == thresholds[use, None])
                & (words < token[use, None])
            ).sum(-1)
            higher = (
                cutoff[row[use], owners[target[use]]] > thresholds[use, None]
            ).sum(-1)
            hits[row[use], target[use]] = higher + tied_before < 10
    return hits.cpu().numpy()


@torch.inference_mode()
def main():
    DEST.mkdir(exist_ok=True, parents=True)
    chunks = [
        torch.load(p, map_location="cpu", weights_only=False)
        for p in sorted((ROOT / "artifacts/hessian-all-v1").glob("fit-*.pt"))
    ]
    keys = [tuple(k) for c in chunks for k in c["keys"]]
    groups = [g for c in chunks for g in c["labels"]]
    split = pd.read_csv(ROOT / "artifacts/published-model-split.csv").query(
        "split=='fit'"
    )
    assert len(keys) == len(set(keys)) == 80 and set(keys) == set(
        zip(split["eval"], split["item"])
    )
    raw = torch.cat([c["h"][:63, :, 0] for c in chunks], dim=1).float().cuda()
    h = get_vectors("J++", raw)
    del chunks, raw
    decode, spec = make_decoder()
    excluded = torch.tensor(spec["excluded"], device=h.device)
    labels = [(i, ids) for i, group in enumerate(groups) for ids in group.values()]
    owners = torch.tensor([i for i, ids in labels], device=h.device)
    width = max(len(ids) for _, ids in labels)
    variants = torch.tensor(
        [ids + [ids[0]] * (width - len(ids)) for _, ids in labels], device=h.device
    )

    def score(states):
        logits = decode(states)
        assert torch.isfinite(logits).all()
        logits.index_fill_(-1, excluded, -torch.inf)
        return exact_hits(logits, owners, variants)

    single = np.concatenate([score(h[i : i + 4]) for i in range(0, len(h), 4)])
    # Verify the tie logic against the complete deterministic vocabulary ranking.
    check = decode(h[:1])
    check.index_fill_(-1, excluded, -torch.inf)
    stable = check.argsort(dim=-1, descending=True, stable=True)[..., :10]
    reference = (
        (stable[:, owners, :, None] == variants[None, :, None, :])
        .any(-1)
        .any(-1)
        .cpu()
        .numpy()
    )
    assert np.array_equal(single[:1], reference)
    as_numpy = owners.cpu().numpy()
    blocks = DEST / "fit-blocks"
    blocks.mkdir(exist_ok=True)
    for start in range(0, len(PAIRS), 64):
        path = blocks / f"{start:04}.npz"
        pairs = PAIRS[start : start + 64]
        if path.exists():
            continue
        rewards = []
        for a, b in pairs:
            fractions = (
                torch.arange(1, 11, device=h.device, dtype=h.dtype)[:, None, None] / 11
            )
            rewards.append(
                np.concatenate(
                    [
                        score(torch.lerp(h[a][None], h[b][None], w))
                        for w in fractions.split(5)
                    ]
                )
            )
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, pairs=np.array(pairs), hits=np.stack(rewards))
        tmp.replace(path)
        if start % 256 == 0:
            print("Fitting pairs:", start + len(pairs), flush=True)
    with (DEST / "fit-keys.json").open("w") as f:
        json.dump(keys, f)
    np.savez_compressed(DEST / "fit-real.npz", hits=single, owners=as_numpy)
    (DEST / "fit.done").touch()


if __name__ == "__main__":
    main()
