"""Fixed scalar curves on 63 layers. Select on 80 fitting items and report 329 held-out items."""

import argparse
import json
import itertools
from pathlib import Path
import torch
import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from depth_common import BANK, make_decoder
from ha_run import OUT, DATA, cohort, load
from lens_evals.readout_evals.readout_evals import ReadoutResiduals

SCALARS = (-1.0, -0.5, -0.25, 0.0, 0.125, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
MIX = (0.0, 0.25, 0.5, 0.75, 1.0)
FIELDS = ("self_h", "first", "mixed", "pair_total", "full_plus_pairs")


def reduce_points(layer, mode, n, keys, points):
    h = first = cross = count = None
    for i in range(n):
        obj = load(DATA / "corrections" / f"L{layer:02d}-N{i:02d}-{mode}.pt")
        if (obj["layer"], obj["index"], obj["mode"], tuple(obj["point"])) != (
            layer,
            i,
            mode,
            tuple(points[i]),
        ) or obj["keys"] != keys:
            raise ValueError(
                f"Correction identity mismatch at layer {layer}, position {i}, mode {mode}"
            )
        if i == 0:
            h = torch.zeros_like(obj["self_h"])
            first = torch.zeros_like(obj["first"])
            cross = torch.zeros_like(first)
            count = torch.zeros_like(obj["valid"], dtype=torch.float32)
        h += obj["self_h"]
        first += obj["first"]
        cross += obj["mixed"]
        count += obj["valid"]
    # Equal weight per available lag, with each lag averaged over valid calibration pairs.
    weights = count.clamp_min(1).reciprocal() / (count > 0).sum(
        1, keepdim=True
    ).clamp_min(1)
    return (
        h.cuda() / n,
        (first * weights[:, :, None]).sum(1).cuda(),
        (cross * weights[:, :, None]).sum(1).cuda(),
    )


def rank_batch(decode, states, excluded, pairs, ids, cutoff=10):
    scores = decode(states)
    if not torch.isfinite(scores).all():
        raise FloatingPointError("invalid decoder output")
    scores.index_fill_(-1, excluded, -float("inf"))
    top = scores.topk(cutoff, -1).values
    threshold = top[pairs]
    best = scores[pairs[:, None], ids].max(-1).values
    ranks = 1 + (threshold > best[:, None]).sum(-1)
    # A fully flat eligible vocabulary contains no retrieval signal. Ordinary
    # ties still use the benchmark's strictly-greater rule.
    tied = top[:, 0] == top[:, -1]
    if tied.any():
        possible = scores[tied]
        possible.index_fill_(-1, excluded, float("inf"))
        flat = torch.zeros_like(tied)
        flat[tied] = possible.amin(-1) == top[tied, 0]
        ranks.masked_fill_(flat[pairs], cutoff + 1)
    return ranks.to("cpu", dtype=torch.uint8).numpy()


def candidates():
    yield "J++", 0.0, 0.0
    for field, x, y in itertools.product(FIELDS, MIX, SCALARS):
        if y != 0:
            yield field, x, y


def main(n):
    OUT.mkdir(parents=True, exist_ok=True)
    decode, spec = make_decoder()
    excluded = torch.tensor(spec["excluded"], device="cuda")
    pp = hf_hub_download(
        "koayon/jpp-lenses",
        "qwen3.6-27b/lens.pt",
        revision="237dab6ea0e611d964bf407f13ba1655f1a6ae43",
        local_files_only=True,
    )
    mats = load(pp)["parameters"]["jacobians"]
    archived = [ReadoutResiduals.load(p) for p in sorted(BANK.glob("eval-*.pt"))]
    states, keys, labels, _ = cohort(0)
    points = json.loads((DATA / "metadata.json").read_text())["points"]
    token_rows = [
        (item, label, ids)
        for item, group in enumerate(labels)
        for label, ids in group.items()
    ]
    pad = max(len(x[2]) for x in token_rows)
    target_ids = torch.tensor(
        [ids + [ids[0]] * (pad - len(ids)) for _, _, ids in token_rows], device="cuda"
    )
    owner = torch.tensor([i for i, _, _ in token_rows], device="cuda")
    configs = list(candidates())
    dest = OUT / f"N{n:02d}"
    dest.mkdir(exist_ok=True)
    assert all(set(ids) - set(spec["excluded"]) for _, _, ids in token_rows)
    for l in range(63):
        path = dest / f"ranks-L{l:02d}.npz"
        if path.exists():
            continue
        states, these, _, _ = cohort(l)
        assert these == keys
        anchor_h = states[:, 0].cuda()
        assert keys[80:] == [("eval", *key) for c in archived for key in c.item_keys]
        # Use the same forward pass for the anchor and Hessian displacement on both splits.
        # The older benchmark cache is an independent control for target order and ranks.
        base = anchor_h @ mats[l].cuda().T
        next_matrix = mats[l + 1].cuda() if l < 62 else None
        modes = {}
        for m in ("plain", "lrp"):
            h, f, c = reduce_points(l, m, n, keys, points)
            if next_matrix is not None:
                f = f @ next_matrix.T
                c = c @ next_matrix.T
            modes[m] = dict(
                self_h=h, first=f, mixed=c, pair_total=f + c, full_plus_pairs=h + f + c
            )
        rows = []
        for family, eta, weight in configs:
            z = (
                base
                if family == "J++"
                else base
                + weight * torch.lerp(modes["plain"][family], modes["lrp"][family], eta)
            )
            chunks = []
            for i in range(0, len(keys), 48):
                select = (owner >= i) & (owner < i + 48)
                chunks.append(
                    rank_batch(
                        decode,
                        z[i : i + 48],
                        excluded,
                        owner[select] - i,
                        target_ids[select],
                    )
                )
            rows.append(np.concatenate(chunks))
        tmp = path.with_suffix(".partial.npz")
        np.savez_compressed(tmp, ranks=np.stack(rows))
        tmp.replace(path)
        print("scored layer", l, flush=True)
    all_layers = np.stack(
        [np.load(dest / f"ranks-L{l:02d}.npz")["ranks"] for l in range(63)]
    )
    ranks = all_layers.min(0)
    pairs = pd.DataFrame(
        [(*keys[i], label) for i, label, _ in token_rows],
        columns=["split", "task", "item", "intermediate"],
    )
    # Frozen depth sweep equivalence check uses paired, ordered, held-out targets.
    previous = OUT.parent / "depth-grid" / "J++.npz"
    with np.load(previous) as prev:
        real = prev["points"][:, 0] == "real"
        assert prev["points"][real, 1].astype(int).tolist() == list(range(63))
        old = prev["ranks"][real]
        selected = (pairs.split == "eval").to_numpy()
        assert np.array_equal(
            np.asarray(
                pairs.loc[selected, ["task", "item", "intermediate"]], dtype=str
            ),
            prev["pairs"],
        )
        reference = all_layers[:, 0, :][:, selected]
        agreement = {k: float(((old <= k) == (reference <= k)).mean()) for k in (5, 10)}
        if min(agreement.values()) < 0.99:
            raise ValueError(f"baseline audit failed {agreement}")
    records = []
    winners = {}
    for k in (5, 10):
        hit = pd.DataFrame((ranks <= k).T)
        item = hit.groupby([pairs.split, pairs.task, pairs.item]).mean()
        task = item.groupby(level=["split", "task"]).mean()
        macro = task.groupby(level="split").mean()
        # Deterministic fit-only selection, ties favor baseline then smaller |weight|.
        idx = min(
            range(len(configs)),
            key=lambda j: (-macro.loc["fit", j], abs(configs[j][2]), j),
        )
        ev = item.xs("eval", level="split")
        rng = np.random.default_rng(0)
        boot = []
        for _, group in ev.groupby(level="task"):
            diff = (group[idx] - group[0]).to_numpy()
            draws = rng.integers(0, len(diff), size=(20000, len(diff)))
            boot.append(diff[draws].mean(1))
        lo, hi = 100 * np.quantile(np.mean(boot, axis=0), [0.025, 0.975])
        winners[k] = dict(
            family=configs[idx][0],
            lrp_share=configs[idx][1],
            scalar=configs[idx][2],
            held_out_macro=100 * macro.loc["eval", idx],
            baseline=100 * macro.loc["eval", 0],
            paired_delta_pp=100 * (macro.loc["eval", idx] - macro.loc["eval", 0]),
            ci95_pp=[lo, hi],
        )
        for j, (family, eta, w) in enumerate(configs):
            records.append(
                dict(
                    k=k,
                    family=family,
                    lrp_share=eta,
                    scalar=w,
                    fit_macro=100 * macro.loc["fit", j],
                    held_out_macro=100 * macro.loc["eval", j],
                    fit_selected=j == idx,
                )
            )
    pd.DataFrame(records).to_csv(dest / "scalar-curves.csv", index=False)
    pairs.to_csv(dest / "targets.csv", index=False)
    result = dict(
        calibration_points=n,
        source_layers=63,
        fit_items=80,
        test_items=329,
        baseline_hit_agreement=agreement[10],
        baseline_hit_agreement_by_k=agreement,
        fit_selected=winners,
    )
    tmp = dest / "summary.tmp"
    tmp.write_text(json.dumps(result, indent=2))
    tmp.replace(dest / "summary.json")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("n", type=int)
    args = p.parse_args()
    with torch.no_grad():
        main(args.n)
