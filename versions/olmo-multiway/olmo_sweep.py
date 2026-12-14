"""Score the frozen Qwen row 4/5 recipes using OLMo's own states and maps."""

import argparse
import os
from pathlib import Path
import sys

import numpy as np
import torch
from od_common import LAYERS, ROOT, SIZES, decoder, load, matrices
from olmo_prefix import PREFIX, PREFIX_DEPTHS, archive

# Local and cluster checkouts use different directory names for the shared sweeps.
scripts = Path(__file__).resolve().parent
sys.path[:0] = [
    str(scripts),
    str(scripts.parent / "multiway-readout"),
    str(scripts.parent / "multiway-run"),
]
from evidence import library, top_ids
from fit_mixtures import normalize
from prefix_evidence import choices
from sweep_profiles import NEAR_FAMILIES, PREFIX_FAMILIES

OUT = ROOT / "results/olmo-multiway-v1"


# Adapt the nearby-position and full-prefix sweeps to OLMo. Track duplicate candidates
# and union coverage.


def transport(raw, jac):
    return torch.bmm(raw.to(device=jac.device, dtype=jac.dtype), jac.transpose(1, 2))


def near_views(z, center, recipes):
    raw = z.flatten(0, 1)
    centered = (z - center).flatten(0, 1)
    for name, (indices, weights) in recipes.items():
        vectors = centered if name in ("center4", "contrast4") else raw
        yield name, (vectors[indices] * weights[:, :, None]).sum(1)


def prefix_views(uid, z, center):
    norm = normalize(z)
    centered = normalize(z - center[:, None, :])
    yield "prefix_real", z[:, :-1].flatten(0, 1)
    yield "prefix_center", centered[:, :-1].flatten(0, 1)
    yield "prefix_change", (norm[:, 1:] - 0.65 * norm[:, :-1]).flatten(0, 1)
    recipes = choices(uid, z.size(1), z.device)
    for name in PREFIX_FAMILIES[3:]:
        k = 4 if name == "far_center4" else int(name[3:])
        layer, token, weights = recipes[k]
        vectors = centered if name == "far_center4" else norm
        yield name, (vectors[layer, token] * weights[:, :, None]).sum(1)


def score_views(views, decode, excluded, labels):
    # Freeze each vocabulary list before looking up any target. Rank 21 is a miss.
    device = excluded.device
    forms = [torch.as_tensor(ids, device=device) for ids in labels.values()]
    assert forms and all(ids.numel() for ids in forms)
    by_family = {}
    for name, vectors in views:
        blocks = []
        for block in vectors.split(192):
            scores = decode(block)
            if not torch.isfinite(scores).all():
                raise FloatingPointError(name)
            scores.index_fill_(1, excluded, -torch.inf)
            ids = top_ids(scores)[:, :20]
            rank = torch.arange(1, 21, device=device)
            blocks.append(
                torch.stack(
                    [
                        torch.where(torch.isin(ids, variants), rank, 21).amin(1)
                        for variants in forms
                    ],
                    dim=1,
                )
                .byte()
                .cpu()
            )
        by_family[name] = torch.cat(blocks).numpy()
    return by_family


@torch.inference_mode()
def main(stage, shard, shards):
    assert 0 <= shard < shards
    device = torch.device("cuda")
    layers = LAYERS if stage == "near" else PREFIX_DEPTHS
    lens = matrices()
    jac = torch.stack([lens[l] for l in layers]).float().to(device)
    del lens
    decode, meta = decoder()
    excluded = torch.tensor(meta["excluded"], device=device)
    recipes = {
        name: (torch.from_numpy(i).to(device), torch.from_numpy(w).to(device))
        for name, (i, w) in library("full", layer_count=len(LAYERS)).items()
    }
    fit = set()
    center = None
    for key, _, _, h in archive("fit"):
        fit.add(key)
        z = transport(h[layers], jac)
        if center is None:
            center = torch.zeros_like(z, dtype=torch.float64)
        center += z.double()
    assert len(fit) == SIZES["fit"]
    center = (center / len(fit)).float()
    out = OUT / stage
    out.mkdir(parents=True, exist_ok=True)
    done = 0
    for index, (key, pos, labels, h) in enumerate(archive("eval")):
        if index % shards != shard:
            continue
        assert key not in fit
        dest = out / f"{index:03d}.npz"
        if not dest.exists():
            uid = f"released-{index:03d}"
            if stage == "near":
                views = near_views(transport(h, jac), center, recipes)
            else:
                batch = load(PREFIX / f"{index:03d}.pt")
                assert tuple(batch["key"]) == key and batch["depths"] == layers
                assert len(batch["ids"]) == pos + 1 and batch["cosine"] > 0.99
                z = transport(batch["h"], jac)
                z[:, -1] = transport(h[layers, :1], jac)[:, 0]
                views = prefix_views(uid, z, center[:, 0])
            ranks = score_views(views, decode, excluded, labels)
            assert tuple(ranks) == (
                NEAR_FAMILIES["full"] if stage == "near" else PREFIX_FAMILIES
            )
            tmp = dest.with_suffix(f".{os.getpid()}.tmp.npz")
            np.savez_compressed(
                tmp, key=key, targets=list(labels), length=pos + 1, **ranks
            )
            tmp.replace(dest)
        done += 1
        if done == 1 or done % 10 == 0:
            print(
                stage, shard, "completed", done, "most recent", index, key, flush=True
            )
    assert done == len(range(shard, SIZES["eval"], shards))
    print("Complete", stage, shard, done, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("near", "prefix"))
    p.add_argument("shards", type=int)
    args = p.parse_args()
    main(args.stage, int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)), args.shards)
