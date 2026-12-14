"""Select OLMo Hessian weights on the fit split and score all five held-out tasks."""

import argparse
import json

import numpy as np
import pandas as pd
import torch

from ha_score import candidates, rank_batch
from od_common import DATA, HESS, ROOT, LAYERS, SIZES, cohort, decoder, load, matrices


def reduce_points(layer, mode, n, keys, points):
    summed = None
    for i in range(n):
        obj = load(DATA / "corrections" / f"L{layer:02d}-N{i:02d}-{mode}.pt")
        if (obj["layer"], obj["index"], obj["mode"], tuple(obj["point"])) != (
            layer,
            i,
            mode,
            tuple(points[i]),
        ) or obj["keys"] != keys:
            raise ValueError(f"Incorrect derivative record at {layer} {mode} {i}")
        if summed is None:
            summed = {
                k: torch.zeros_like(obj[k], dtype=torch.float32)
                for k in ("self_h", "first", "mixed", "valid")
            }
        for key in summed:
            summed[key] += obj[key]
    count = summed["valid"]
    w = count.clamp_min(1).reciprocal() / (count > 0).sum(1, keepdim=True).clamp_min(1)
    return (
        (summed["self_h"] / n).cuda(),
        (summed["first"] * w[:, :, None]).sum(1).cuda(),
        (summed["mixed"] * w[:, :, None]).sum(1).cuda(),
    )


@torch.no_grad()
def run(n):
    dest = HESS / f"N{n:02d}"
    dest.mkdir(parents=True, exist_ok=True)
    decode, meta = decoder()
    excluded = torch.tensor(meta["excluded"], device="cuda")
    _, keys, labels, _ = cohort(0)
    rows = [
        (i, word, ids) for i, group in enumerate(labels) for word, ids in group.items()
    ]
    pairs = pd.DataFrame(
        [(*keys[i], word) for i, word, _ in rows],
        columns=["split", "task", "item", "intermediate"],
    )
    assert all(set(ids) - set(meta["excluded"]) for _, _, ids in rows)
    fits = (pairs.split == "fit").to_numpy()
    target_keys = ["task", "item", "intermediate"]
    archived = ROOT / "results/meeting-olmo-v1"
    saved = pd.read_csv(archived / "targets.csv", keep_default_na=False)
    ordering = pd.MultiIndex.from_frame(saved[target_keys]).get_indexer(
        pd.MultiIndex.from_frame(pairs.loc[~fits, target_keys])
    )
    assert len(ordering) == 286 and set(ordering) == set(range(286))
    width = max(len(ids) for _, _, ids in rows)
    target_ids = torch.tensor(
        [ids + [ids[0]] * (width - len(ids)) for _, _, ids in rows], device="cuda"
    )
    owner = torch.tensor([i for i, _, _ in rows], device="cuda")
    configs = list(candidates())
    mats = matrices()
    for l in LAYERS:
        path = dest / f"ranks-L{l:02d}.npz"
        if path.exists():
            continue
        states, these, _, _ = cohort(l)
        assert these == keys
        base = states[:, 0].cuda() @ mats[l].cuda().float().T
        modes = {}
        for mode in ("plain", "lrp"):
            h, f, c = reduce_points(l, mode, n, keys, meta["points"])
            if l < LAYERS[-1]:
                next_matrix = mats[l + 1].cuda().float()
                f, c = f @ next_matrix.T, c @ next_matrix.T
            modes[mode] = dict(
                self_h=h, first=f, mixed=c, pair_total=f + c, full_plus_pairs=h + f + c
            )
        rank = []
        for family, eta, weight in configs:
            z = (
                base
                if family == "J++"
                else base
                + weight * torch.lerp(modes["plain"][family], modes["lrp"][family], eta)
            )
            rank.append(rank_batch(decode, z, excluded, owner, target_ids))
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, ranks=np.stack(rank))
        tmp.replace(path)
        print("scored", n, l, flush=True)
    cube = np.stack([np.load(dest / f"ranks-L{l:02d}.npz")["ranks"] for l in LAYERS])
    old = np.stack(
        [np.load(archived / f"layer-{l:02d}.npz")["ranks"][0, ordering] for l in LAYERS]
    )
    agreement = {
        k: float(((old <= k) == (cube[:, 0, :][:, ~fits] <= k)).mean()) for k in (5, 10)
    }
    if min(agreement.values()) < 0.99:
        raise ValueError(f"baseline hit audit {agreement}")
    rows = []
    winners = {}
    ranks = cube.min(0)
    for k in (5, 10):
        hit = pd.DataFrame((ranks <= k).T)
        item = hit.groupby([pairs.split, pairs.task, pairs.item]).mean()
        task = item.groupby(level=["split", "task"]).mean()
        macro = task.groupby(level="split").mean()
        idx = min(
            range(len(configs)),
            key=lambda j: (-macro.loc["fit", j], abs(configs[j][2]), j),
        )
        ev = item.xs("eval", level="split")
        rng = np.random.default_rng(0)
        boot = []
        for _, group in ev.groupby(level="task"):
            diff = (group[idx] - group[0]).to_numpy()
            boot.append(
                diff[rng.integers(0, len(diff), size=(20000, len(diff)))].mean(1)
            )
        winners[k] = dict(
            family=configs[idx][0],
            lrp_share=configs[idx][1],
            scalar=configs[idx][2],
            held_out_macro=100 * macro.loc["eval", idx],
            baseline=100 * macro.loc["eval", 0],
            paired_delta_pp=100 * (macro.loc["eval", idx] - macro.loc["eval", 0]),
            ci95_pp=(100 * np.quantile(np.mean(boot, axis=0), [0.025, 0.975])).tolist(),
            per_task=(100 * task.xs("eval")[idx]).to_dict(),
            baseline_per_task=(100 * task.xs("eval")[0]).to_dict(),
        )
        for j, (family, eta, w) in enumerate(configs):
            rows.append(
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
    pd.DataFrame(rows).to_csv(dest / "scalar-curves.csv", index=False)
    pairs.to_csv(dest / "targets.csv", index=False)
    result = dict(
        model=meta["model"],
        calibration_points=n,
        source_layers=len(LAYERS),
        items=SIZES,
        baseline_hit_agreement_by_k=agreement,
        fit_selected=winners,
    )
    tmp = dest / "summary.tmp"
    tmp.write_text(json.dumps(result, indent=2))
    tmp.replace(dest / "summary.json")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("n", type=int, choices=(1, 16))
    run(parser.parse_args().n)
