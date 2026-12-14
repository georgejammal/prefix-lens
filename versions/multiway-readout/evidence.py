"""Collect label-blind vocabulary evidence from frozen single and mixed J++ states."""

import argparse
import json

import numpy as np
import torch
from depth_common import make_decoder
from prepare import DATA, OUT
from sweep_profiles import NEAR_FAMILIES, near_folder

SEED = 241207
N = 1024
TOP = 64


def library(profile="row4", *, layer_count=63):
    names = NEAR_FAMILIES[profile]
    rng = np.random.default_rng(SEED)
    families = {}

    def multi(k, cross):
        depth = np.stack(
            [np.sort(rng.choice(layer_count, size=k, replace=False)) for _ in range(N)]
        )
        # The higher depths and earlier depths play interchangeable roles in the lag draw.
        lag = np.zeros((N, k), dtype=int)
        if cross:
            lag = rng.integers(0, 4, (N, k))
            for i in range(N):
                a, b = rng.choice(k, size=2, replace=False)
                lag[i, a] = 0
                lag[i, b] = rng.integers(1, 4)
        weight = rng.dirichlet(np.full(k, 1.2), size=N).astype("float32")
        weight[::3] = 1 / k
        return depth * 4 + lag, weight

    slots = np.arange(4 * layer_count)
    families["real"] = (slots[::4, None], np.ones((layer_count, 1), "f"))
    families["other_real"] = (
        slots[slots % 4 != 0, None],
        np.ones((3 * layer_count, 1), "f"),
    )
    # Draw the original sequence through arity four, even for unused families,
    # so the retained layer indices, token positions and weights stay identical.
    arities = (2, 3, 4, 8) if profile == "full" else (2, 3, 4)
    for k in arities:
        same, ws = multi(k, False)
        # Reuse depths and weights between same-position and cross-position conditions.
        lag = rng.integers(0, 4, (N, k))
        for i in range(N):
            a, b = rng.choice(k, size=2, replace=False)
            lag[i, a] = 0
            lag[i, b] = rng.integers(1, 4)
        families[f"k{k}"] = (same, ws)
        families[f"cross{k}"] = (same + lag, ws.copy())
    ids, w = families["cross4"]
    families["center4"] = (ids, w)
    # For one endpoint subtract its training mean and reverse its coefficient to suppress background.
    signed = w.copy()
    signed[:, -1] *= -0.75
    families["contrast4"] = (ids, signed)
    return {name: families[name] for name in names}


def top_ids(scores):
    # Compute an exact, fixed-length list with a deterministic tie break.
    values, ids = scores.topk(TOP + 16, dim=-1)
    idsort = ids.argsort(dim=-1)
    ids = ids.gather(-1, idsort)
    values = values.gather(-1, idsort)
    ordered = values.argsort(dim=-1, descending=True, stable=True)
    sorted_vals = values.gather(-1, ordered)
    result = ids.gather(-1, ordered)[:, :TOP]
    tied = sorted_vals[:, TOP - 1] == sorted_vals[:, -1]
    if tied.any():
        result[tied] = scores[tied].argsort(dim=-1, descending=True, stable=True)[
            :, :TOP
        ]
    return result.to(torch.int32)


@torch.inference_mode()
def main(shard, shards, profile="row4"):
    families = library(profile)
    metadata = {
        name: {"slots": ids.tolist(), "weights": ws.tolist()}
        for name, (ids, ws) in families.items()
    }
    out = OUT / near_folder(profile)
    out.mkdir(exist_ok=True)
    if shard == 0:
        filename = "recipes.json" if profile == "full" else f"recipes-{profile}.json"
        (OUT / filename).write_text(json.dumps(metadata, separators=(",", ":")))
    tables = {
        name: (torch.tensor(idx, device="cuda"), torch.tensor(w, device="cuda"))
        for name, (idx, w) in families.items()
    }
    decoder, spec = make_decoder()
    excluded = torch.tensor(spec["excluded"], device="cuda")
    assert len(excluded) == 6116
    center = (
        torch.load(DATA / "fit-center.pt", map_location="cpu", weights_only=True)
        .cuda()
        .reshape(252, 5120)
    )
    uids = json.loads((DATA / "transport.done").read_text())
    # Ensure each shard includes fitting, fresh, and released items.
    for n, uid in enumerate(uids[shard::shards]):
        dest = out / f"{uid}.npz"
        if dest.exists():
            continue
        z = (
            torch.load(
                DATA / "transported" / f"{uid}.pt",
                map_location="cpu",
                weights_only=True,
            )
            .cuda()
            .reshape(252, 5120)
        )
        names = list(tables)
        features = []
        for name, (slots, weights) in tables.items():
            vectors = z - center if name in ("center4", "contrast4") else z
            views = []
            for idx, w in zip(slots.split(96), weights.split(96)):
                h = (vectors[idx] * w[:, :, None]).sum(1)
                logits = decoder(h)
                if not torch.isfinite(logits).all():
                    raise FloatingPointError(uid)
                logits.index_fill_(-1, excluded, -torch.inf)
                views.append(top_ids(logits).cpu().numpy())
            views = np.concatenate(views)
            vocab = logits.size(-1)
            best = np.full(vocab, TOP + 1, dtype=np.uint8)
            ranks = np.arange(1, TOP + 1, dtype=np.uint8)
            np.minimum.at(best, views, ranks[None, :])
            votes = (
                np.bincount(views[:, :10].ravel(), minlength=vocab)
                .clip(0, 65535)
                .astype(np.uint16)
            )
            support = (
                np.bincount(views.ravel(), minlength=vocab)
                .clip(0, 65535)
                .astype(np.uint16)
            )
            features.append((best, votes, support))
            if name == "real":
                real = views
            if name == "other_real":
                other = views
        keep = np.flatnonzero(np.minimum.reduce([f[0] for f in features]) <= TOP)
        tmp = dest.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp,
            uid=uid,
            ids=keep.astype(np.int32),
            families=names,
            best=np.stack([f[0][keep] for f in features]),
            v10=np.stack([f[1][keep] for f in features]),
            v64=np.stack([f[2][keep] for f in features]),
            real=real,
            other=other,
        )
        tmp.replace(dest)
        if n % 12 == 0:
            print("Finished", uid, n + 1, flush=True)
    print("Shard complete", shard, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("shard", type=int)
    parser.add_argument("shards", type=int)
    parser.add_argument(
        "--profile",
        choices=NEAR_FAMILIES,
        default="row4",
        help="row4 also supplies every nearby family needed for row5",
    )
    args = parser.parse_args()
    main(args.shard, args.shards, args.profile)
