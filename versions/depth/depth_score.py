"""Score all real and interpolated residuals with the released candidate and tie conventions."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from torch.nn import functional as F

from depth_common import BANK, OUT, ROOT, LAYERS, PAPER, make_decoder
from lens_evals.readout_evals.readout_evals import ReadoutResiduals
from workspace_lens.utils import load_lens_file

# Compare seven layers, all layers, interpolated depths and the unembedding baselines on
# the same prompts.


def paths():
    seq = np.arange(63)
    rng = np.random.default_rng(0)
    while True:
        seq[1:-1] = rng.permutation(np.arange(1, 62))
        if (np.abs(np.diff(seq)) > 1).all():
            break
    return {
        "adjacent": list(zip(LAYERS[:-1], LAYERS[1:])),
        "shuffled": [tuple(map(int, x)) for x in zip(seq[:-1], seq[1:])],
    }


def get_vectors(method, residual):
    if method == "J++":
        path = hf_hub_download(
            "koayon/jpp-lenses",
            "qwen3.6-27b/lens.pt",
            revision="237dab6ea0e611d964bf407f13ba1655f1a6ae43",
            local_files_only=True,
        )
        model = load_lens_file(path, hf_model_name="Qwen/Qwen3.6-27B")
        assert list(sorted(model.source_layers)) == LAYERS
        return torch.stack([model.transport(x, l) for l, x in enumerate(residual)])
    if method == "Tuned":
        saved = torch.load(
            ROOT / "artifacts/Qwen3.6-27B/tuned.pt",
            map_location="cpu",
            weights_only=True,
        )
        output = []
        for layer, h in enumerate(residual):
            s = (
                saved[layer]
                if layer in PAPER
                else torch.load(
                    BANK / f"tuned-{layer:02d}.pt",
                    map_location="cpu",
                    weights_only=True,
                )["state"]
            )
            output.append(h + F.linear(h, s["weight"].cuda(), s["bias"].cuda()))
        return torch.stack(output)
    assert method == "Logit"
    return residual


def score(method):
    assert (BANK / "eval.done").exists()
    OUT.mkdir(exist_ok=True, parents=True)
    decode, meta = make_decoder()
    chunks = [ReadoutResiduals.load(p) for p in sorted(BANK.glob("eval-*.pt"))]
    keys = [k for c in chunks for k in c.item_keys]
    labels = [z for c in chunks for z in c.candidate_ids_P_list]
    assert len(set(keys)) == len(keys) == 329
    residual = torch.stack(
        [torch.cat([c.residuals_L_dict_PN[l] for c in chunks]).cuda() for l in LAYERS]
    )
    h = get_vectors(method, residual)
    del residual, chunks
    assert torch.isfinite(h).all() and (h.abs().amax(-1) > 0).all()
    excluded = torch.tensor(meta["excluded"], device="cuda")
    mask = set(meta["excluded"])
    assert all(set(ids) - mask for d in labels for ids in d.values())
    pairs = [
        (task, name, label) for (task, name), d in zip(keys, labels) for label in d
    ]
    pair_index = [i for i, d in enumerate(labels) for _ in d]
    tokens = [ids for d in labels for ids in d.values()]
    assert len(pairs) == 526 and len(set(pairs)) == 526
    max_width = max(map(len, tokens))
    ids = torch.tensor(
        [row + [row[0]] * (max_width - len(row)) for row in tokens], device="cuda"
    )
    edges = paths()
    points = [("real", l, l, 0) for l in LAYERS]
    points.extend(
        (mode, l, r, n)
        for mode, links in edges.items()
        for l, r in links
        for n in (1, 2, 3, 4, 5)
    )
    rank_list = []
    for offset in range(0, len(points), 6):
        segment = points[offset : offset + 6]
        left, right, fraction = zip(*[(a, b, n / 6) for _, a, b, n in segment])
        q = h[list(left)].lerp(
            h[list(right)], torch.tensor(fraction, device="cuda")[:, None, None]
        )
        batches = []
        for start in range(0, len(keys), 48):
            end = min(start + 48, len(keys))
            selected = [i for i, src in enumerate(pair_index) if start <= src < end]
            src = torch.tensor([pair_index[i] - start for i in selected], device="cuda")
            logits = decode(q[:, start:end])
            assert torch.isfinite(logits).all()
            logits.index_fill_(-1, excluded, -float("inf"))
            top = logits.topk(10, dim=-1).values[:, src]
            candidates = logits[:, src[:, None], ids[selected]].amax(-1)
            # Counting only the ten largest scores exactly preserves rank <= 10, including ties.
            ranks = 1 + (top > candidates.unsqueeze(-1)).sum(-1)
            batches.append(ranks.to(torch.uint8))
        rank_list.append(torch.cat(batches, dim=1).cpu().numpy())
        if offset % 120 == 0:
            print(method, offset, "/", len(points), flush=True)
    ranks = np.concatenate(rank_list)
    assert ranks.shape == (683, len(pairs)) and ranks.min() >= 1 and ranks.max() == 11
    tmp = OUT / f".{method}.npz"
    np.savez_compressed(
        tmp,
        ranks=ranks,
        points=np.asarray(points, dtype=str),
        pairs=np.asarray(pairs, dtype=str),
    )
    tmp.replace(OUT / f"{method}.npz")
    print("Finished", method, os.environ.get("SLURM_JOB_ID"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("method", choices=["J++", "Logit", "Tuned"], nargs="+")
    args = p.parse_args()
    with torch.inference_mode():
        for method in args.method:
            score(method)
