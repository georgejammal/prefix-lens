"""Evaluate uniformly spaced interior points on the original fixed, nonadjacent layer paths."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from depth_common import ROOT
from od_grid import store


def qwen_inputs(method="J++"):
    from depth_common import BANK, OUT, LAYERS, make_decoder
    from depth_score import get_vectors, paths
    from lens_evals.readout_evals.readout_evals import ReadoutResiduals

    chunks = [ReadoutResiduals.load(p) for p in sorted(BANK.glob("eval-*.pt"))]
    keys = [key for chunk in chunks for key in chunk.item_keys]
    labels = [group for chunk in chunks for group in chunk.candidate_ids_P_list]
    residual = torch.stack(
        [
            torch.cat([chunk.residuals_L_dict_PN[l] for chunk in chunks]).cuda()
            for l in LAYERS
        ]
    )
    h = get_vectors(method, residual)
    del residual, chunks
    with np.load(OUT / f"{method}.npz", allow_pickle=False) as old:
        kind, left, right, sixth = old["points"].T
        left, right, sixth = (x.astype(int) for x in (left, right, sixth))
        edges = list(
            zip(
                left[(kind == "shuffled") & (sixth == 1)].tolist(),
                right[(kind == "shuffled") & (sixth == 1)].tolist(),
            )
        )
        assert edges == paths()["shuffled"] and left[kind == "real"].tolist() == LAYERS
        real = old["ranks"][kind == "real"]
        control = old["ranks"][(kind == "shuffled") & (sixth == 3)][0]
        ref_pairs = old["pairs"]
    decode, meta = make_decoder()
    return h, keys, labels, decode, meta, edges, real, control, ref_pairs


def olmo_inputs(method="Logit"):
    from od_grid import make_vectors
    from od_common import DEPTH, decoder

    h, keys, labels = make_vectors(method)
    p = DEPTH / method
    prior = json.loads((p / "summary.json").read_text())
    edges = [tuple(x) for x in prior["pairs"]["nonadjacent"]]
    assert prior["method"] == method and prior["items"] == 227 and prior["seed"] == 0
    a, b = edges[0]
    with np.load(p / f"nonadjacent-{a:02d}-{b:02d}.npz", allow_pickle=False) as old:
        idx = np.flatnonzero((old["fractions"] == [1, 2]).all(axis=1))
        assert len(idx) == 1
        control = old["ranks"][idx[0]]
    with np.load(p / "real.npz", allow_pickle=False) as old:
        real = old["ranks"]
    cols = ["task", "item", "intermediate"]
    ref_pairs = pd.read_csv(p / "targets.csv", dtype=str, keep_default_na=False)[
        cols
    ].to_numpy()
    decode, meta = decoder()
    return (
        h,
        [key[1:] for key in keys],
        labels,
        decode,
        meta,
        edges,
        real,
        control,
        ref_pairs,
    )


def make_qwen_ranker(decode, excluded, owners, ids, n_items, cutoff=10):
    # Preserve the original item batch, final normalization, BF16 decoding and strict-greater ties.
    batches = []
    for start in range(0, n_items, 48):
        mask = (owners >= start) & (owners < start + 48)
        batches.append((start, owners[mask] - start, ids[mask]))

    def rank(vectors):
        chunks = []
        for start, local, targets in batches:
            scores = decode(vectors[:, start : start + 48])
            if not torch.isfinite(scores).all():
                raise FloatingPointError("Nonfinite Qwen readout")
            scores.index_fill_(-1, excluded, -torch.inf)
            top = scores.topk(cutoff, -1).values[:, local]
            best = scores[:, local[:, None], targets].amax(-1)
            chunks.append((1 + (top > best[..., None]).sum(-1)).byte().cpu().numpy())
        return np.concatenate(chunks, axis=1)

    return rank


def make_olmo_ranker(decode, excluded, owners, ids, cutoff=10):
    from ha_score import rank_batch

    return lambda vectors: np.stack(
        [rank_batch(decode, x, excluded, owners, ids, cutoff=cutoff) for x in vectors]
    )


def recall(ranks, frame, cutoffs=(5, 10)):
    out = {}
    for k in cutoffs:
        hit = pd.Series(ranks <= k, index=pd.MultiIndex.from_frame(frame))
        task = (
            100
            * hit.groupby(level=["task", "item"]).mean().groupby(level="task").mean()
        )
        out[k] = dict(
            macro=float(task.mean()), per_task=task.to_dict(), hits=int(hit.sum())
        )
    return out


@torch.inference_mode()
def run(model, n):
    olmo = model == "olmo"
    h, keys, labels, decode, meta, edges, real, control, ref_pairs = (
        olmo_inputs() if olmo else qwen_inputs()
    )
    expect = (31, 227, 286) if olmo else (63, 329, 526)
    assert h.shape[:2] == expect[:2] and len(set(keys)) == len(keys) == expect[1]
    assert len(edges) == expect[0] - 1 and all(abs(a - b) > 1 for a, b in edges)
    rows = [
        (i, *key, word, ids)
        for i, (key, group) in enumerate(zip(keys, labels, strict=True))
        for word, ids in group.items()
    ]
    frame = pd.DataFrame(
        [r[1:4] for r in rows], columns=["task", "item", "intermediate"]
    )
    assert len(frame) == expect[2] and np.array_equal(frame.to_numpy(), ref_pairs)
    assert real.shape == (expect[0], expect[2])
    owners = torch.tensor([r[0] for r in rows], device="cuda")
    width = max(len(r[4]) for r in rows)
    ids = torch.tensor(
        [r[4] + [r[4][0]] * (width - len(r[4])) for r in rows], device="cuda"
    )
    excluded = torch.tensor(meta["excluded"], device="cuda")
    rank = (
        make_olmo_ranker(decode, excluded, owners, ids)
        if olmo
        else make_qwen_ranker(decode, excluded, owners, ids, len(keys))
    )
    step = 1 if olmo else 6

    def interpolate(a, b, weights):
        if olmo:
            return torch.lerp(h[a], h[b], weights[0])[None]
        w = torch.tensor(weights, device=h.device, dtype=h.dtype)[:, None, None]
        return torch.lerp(h[a][None], h[b][None], w)

    a, b = edges[0]
    replay = np.stack(
        [
            rank(h[a : a + 1])[0],
            rank(h[b : b + 1])[0],
            rank(interpolate(a, b, [0.5]))[0],
        ]
    )
    archived = np.stack([real[a], real[b], control])
    agreement = {k: float(np.mean((replay <= k) == (archived <= k))) for k in (5, 10)}
    if min(agreement.values()) < 0.99:
        raise ValueError(f"Original endpoint and midpoint replay failed: {agreement}")
    print("checked archived endpoint/midpoint", model, n, agreement, flush=True)
    dest = ROOT / "results/nonadjacent-dense-v1" / model / f"N{n:04d}"
    dest.mkdir(parents=True, exist_ok=True)
    frame.to_csv(dest / "targets.csv", index=False)
    best = real.min(axis=0)
    baseline = recall(best, frame)
    for a, b in edges:
        path = dest / f"pair-{a:02d}-{b:02d}.npz"
        if not path.is_file():
            ranks = []
            for start in range(1, n + 1, step):
                weights = [j / (n + 1) for j in range(start, min(start + step, n + 1))]
                ranks.append(rank(interpolate(a, b, weights)))
            store(
                path,
                ranks=np.concatenate(ranks),
                edge=np.array([a, b]),
                denominator=np.array(n + 1),
            )
        with np.load(path, allow_pickle=False) as cp:
            ranks = cp["ranks"]
            assert tuple(cp["edge"]) == (a, b) and int(cp["denominator"]) == n + 1
            assert (
                ranks.shape == (n, len(frame))
                and ranks.min() >= 1
                and ranks.max() <= 11
            )
            best = np.minimum(best, ranks.min(0))
        print("finished pair", a, b, flush=True)
    out = dict(
        model=meta["model"],
        lens="Logit Lens" if olmo else "J++",
        items=len(keys),
        targets=len(rows),
        real_layers=expect[0],
        blends_per_pair=n,
        denominator=n + 1,
        readout_positions=expect[0] + n * len(edges),
        nonadjacent_pairs=edges,
        seed=0,
        real_layers_only=baseline,
        with_interpolation=recall(best, frame),
        replay_agreement=agreement,
    )
    tmp = dest / "summary.tmp"
    tmp.write_text(json.dumps(out, indent=2))
    tmp.replace(dest / "summary.json")
    print(json.dumps(out["with_interpolation"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=("olmo", "qwen"))
    args = p.parse_args()
    n = (
        1000
        if args.model == "olmo"
        else (100, 200, 1000)[int(os.environ["SLURM_ARRAY_TASK_ID"])]
    )
    run(args.model, n)
