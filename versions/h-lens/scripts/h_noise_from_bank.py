"""Reuse full-cohort contractions for independent-position and empirical-bootstrap noise estimates."""

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch


def noise_table(means, sizes, keys, layers):
    """means maps sample count to a (draw, layer, displacement, residual) tensor."""
    reference = means[max(sizes)]
    rows = []
    for n in sizes:
        values = means[n]
        signal = values.mean(0)
        noise = (values - signal).square().sum(-1).sum(0).div(len(values) - 1).sqrt()
        snr = signal.norm(dim=-1) / noise.clamp_min(1e-12)
        other = (reference.sum(0) - reference) / (len(reference) - 1)
        cosine = torch.nn.functional.cosine_similarity(values, other, dim=-1).mean(0)
        for j, layer in enumerate(layers):
            for i, (task, item) in enumerate(keys):
                rows.append(
                    dict(
                        layer=layer,
                        n=n,
                        task=task,
                        item=item,
                        snr=float(snr[j, i]),
                        cosine_to_other_blocks=float(cosine[j, i]),
                    )
                )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    args = parser.parse_args()
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    root = Path("..").resolve()
    tag = args.model.split("/")[-1]
    out = root / "artifacts" / tag
    p4 = root / "results/P4" / tag
    start = time.monotonic()
    source = json.loads(
        (root / "results/E2" / tag / "calibration-256/result.json").read_text()
    )
    coords = [tuple(p) for p in source["positions"]]
    assert len(coords) == len(set(coords)) == 256
    layers = [3, 7, 10, 14, 17, 21, 24]
    ids = json.loads((p4 / "breadth/layer-3/result.json").read_text())
    keys = [tuple(k) for k in ids["displacement_keys"]]
    first32 = [[tuple(c) for c in block] for block in ids["blocks"]]
    used = {c for block in first32 for c in block}
    assert len(used) == 160 and len(keys) == len(set(keys)) == 200
    available = [i for i, c in enumerate(coords) if c not in used]
    extra = np.array(available[:160], dtype=int).reshape(5, 32)
    blocks64 = [a + [coords[i] for i in b] for a, b in zip(first32, extra, strict=True)]
    assert len({p for block in blocks64 for p in block}) == 320

    sizes = [16, 32, 64, 128, 256]
    empirical = np.random.default_rng(87).integers(0, 256, size=(5, 256))
    weights = []
    for n in sizes:
        weights.extend(np.bincount(row[:n], minlength=256) / n for row in empirical)
    for row in extra:
        weights.append(np.bincount(row, minlength=256) / 64)
    weight = torch.tensor(np.asarray(weights), dtype=torch.float64)
    pieces = out / "contributions-held-out-rlens"
    first = torch.load(pieces / "point-000.pt", weights_only=True)
    order = {tuple(key): i for i, key in enumerate(first["keys"])}
    selected = torch.tensor([order[k] for k in keys])
    total = torch.zeros(
        len(weights),
        len(layers) * len(keys) * first["values"][layers[0]].shape[-1],
        dtype=torch.float64,
    )
    for offset in range(0, 256, 8):
        tensors = []
        for i in range(offset, offset + 8):
            p = torch.load(pieces / f"point-{i:03}.pt", weights_only=True)
            assert tuple(p["point"]) == coords[i] and p["keys"] == first["keys"]
            tensors.append(torch.stack([p["values"][l][selected] for l in layers]))
        data = torch.stack(tensors).double().reshape(len(tensors), -1)
        total.addmm_(weight[:, offset : offset + len(tensors)], data)
    total = total.reshape(len(weights), len(layers), len(keys), -1)
    empirical_means = {n: total[j * 5 : (j + 1) * 5] for j, n in enumerate(sizes)}
    broad = {n: torch.zeros_like(total[-5:]) for n in [16, 32]}
    for j, l in enumerate(layers):
        folder = out / "snr-breadth" / f"layer-{l}"
        for b in range(5):
            one = torch.load(folder / f"block-{b}-offset-0.pt", weights_only=True)
            two = torch.load(folder / f"block-{b}-offset-16.pt", weights_only=True)
            assert one["keys"] == two["keys"] == keys
            assert one["positions"] + two["positions"] == first32[b]
            broad[16][b, j] = one["sum"] / 16
            broad[32][b, j] = (one["sum"] + two["sum"]) / 32
    broad[64] = broad[32] * 0.5 + total[-5:]
    for name, means, ns, inputs, scope in [
        (
            "breadth-64",
            broad,
            [16, 32, 64],
            blocks64,
            "Five disjoint position blocks. May share source documents. Each N=64 draw extends its N=32 prefix.",
        ),
        (
            "empirical-256",
            empirical_means,
            sizes,
            empirical.tolist(),
            "Five independent bootstrap draws with replacement within the same finite pool of 256 positions. Conditional empirical precision; repeated coordinates allowed.",
        ),
    ]:
        dest = p4 / name
        dest.mkdir(exist_ok=True)
        raw = noise_table(means, ns, keys, layers)
        raw.to_csv(dest / "raw.csv.gz", index=False)
        raw.groupby(["layer", "n"])[["snr", "cosine_to_other_blocks"]].median().to_csv(
            dest / "medians.csv"
        )
        if name == "breadth-64":
            original = pd.concat(
                [
                    pd.read_csv(
                        p4 / "breadth" / f"layer-{l}" / "raw.csv.gz",
                        keep_default_na=False,
                    )
                    for l in layers
                ]
            )
            paired = raw[raw.n <= 32].merge(
                original,
                on=["layer", "n", "task", "item"],
                suffixes=("_new", "_previous"),
                validate="one_to_one",
            )
            assert len(paired) == 2800 and np.allclose(
                paired.snr_new, paired.snr_previous, rtol=1e-8
            )
        details = dict(
            model=args.model,
            split="held-out",
            displacements=200,
            draws=5,
            sample_counts=ns,
            scope=scope,
            displacement_keys=keys,
            draws_or_indices=inputs,
            empirical_pool_coordinates=coords if name == "empirical-256" else None,
            bootstrap_seed=87 if name == "empirical-256" else None,
            slurm_job=os.environ.get("SLURM_JOB_ID"),
            elapsed_seconds=time.monotonic() - start,
        )
        (dest / "result.json").write_text(json.dumps(details, indent=2))


if __name__ == "__main__":
    main()
