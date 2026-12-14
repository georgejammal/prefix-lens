"""Estimate calibration noise from five disjoint, 64-position draws without test labels."""

import argparse, fcntl, os
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from h_full import compute_batch
from hlens.graph import TransportGraph
from lens_evals.readout_evals.readout_evals import ReadoutResiduals
from workspace_lens import get_hf_model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--held-out-long", action="store_true")
    p.add_argument(
        "--fill-layers",
        nargs="+",
        type=int,
        help="Compute only the specified source-layer checkpoints for the main run.",
    )
    args = p.parse_args()
    split = "held-out" if args.held_out_long else "fit"
    name = "long-held-out" if args.held_out_long else "independent"
    maximum = 256 if args.held_out_long else 64
    count = 8 if args.held_out_long else 32
    root = Path("..").resolve()
    tag = args.model.split("/")[-1]
    out = root / "artifacts" / tag
    dest = root / "results/P4" / tag / name
    dest.mkdir(exist_ok=True, parents=True)
    if not args.fill_layers:
        guard = (dest / "run.lock").open("a")
        fcntl.flock(guard.fileno(), fcntl.LOCK_EX)
    if (dest / "result.json").exists():
        return
    means = torch.load(out / "means.pt", weights_only=True)
    cache = ReadoutResiduals.load(out / (split + "-residuals.pt"))
    layers = sorted(means)
    if args.fill_layers and not set(args.fill_layers).issubset(layers):
        raise ValueError("requested unknown source layer")
    data = cache.residuals_L_dict_PN
    keys = cache.item_keys
    sel = np.random.default_rng(84).choice(
        len(keys), min(count, len(keys)), replace=False
    )
    model = get_hf_model(args.model, attn_implementation="eager")
    model._hf_model.float().eval().requires_grad_(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    vectors = {l: (data[l][sel] - means[l]).to(model.input_device) for l in layers}
    docs = json.loads((root / "artifacts/prompts.json").read_text())[:64]
    ids = [model.encode(t, max_length=128) for t in docs]
    coords = [(i, s) for i, x in enumerate(ids) for s in range(16, x.shape[1] - 1)]
    blocks = np.random.default_rng(85).choice(
        len(coords), size=(5, maximum), replace=False
    )
    checkpoints = out / ("snr-" + name)
    checkpoints.mkdir(exist_ok=True)
    all_means = {}
    for layer in args.fill_layers or layers:
        file = checkpoints / f"layer-{layer}.pt"
        layer_guard = (checkpoints / f"layer-{layer}.lock").open("a")
        fcntl.flock(layer_guard.fileno(), fcntl.LOCK_EX)
        if file.exists():
            all_means[layer] = torch.load(file, weights_only=True)
            continue
        # Group by prompt to reuse the exact cached prefix across changing source positions.
        positions = sorted(
            (coords[j], b, k)
            for b, block in enumerate(blocks)
            for k, j in enumerate(block)
        )
        samples = torch.zeros(5, maximum, len(sel), model.d_model, dtype=torch.float32)
        prev = None
        for (d, s), b, k in positions:
            if prev != d:
                graph = TransportGraph(model, ids[d], layer)
                prev = d
            deriv = graph.derivatives(s, "rlens")
            samples[b, k] = torch.cat(
                [
                    compute_batch(deriv, graph.base[0, s], v, "rlens")
                    for v in vectors[layer].split(8)
                ]
            ).cpu()
        prefixes = {
            n: samples[:, :n].mean(1)
            for n in [1, 2, 4, 8, 16, 32, 64, 128, 256]
            if n <= maximum
        }
        partial = file.with_suffix(f".{os.getpid()}.partial")
        torch.save(prefixes, partial)
        partial.replace(file)
        all_means[layer] = prefixes
        print("independent SNR layer", layer, flush=True)
    if args.fill_layers:
        return
    rows = []
    for layer, values in all_means.items():
        for n, z in values.items():
            signal = z.mean(0).norm(dim=-1)
            noise = (z - z.mean(0)).square().sum(-1).sum(0).div(len(z) - 1).sqrt()
            other = (values[maximum].sum(0) - values[maximum]) / (len(z) - 1)
            sim = torch.nn.functional.cosine_similarity(z, other, dim=-1).mean(0)
            for i, idx in enumerate(sel):
                task, key = keys[idx]
                rows.append(
                    dict(
                        layer=layer,
                        n=n,
                        task=task,
                        item=key,
                        snr=float(signal[i] / noise[i].clamp_min(1e-12)),
                        cosine_to_other_blocks=float(sim[i]),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(dest / "raw.csv.gz", index=False)
    df.groupby(["layer", "n"])[["snr", "cosine_to_other_blocks"]].median().to_csv(
        dest / "medians.csv"
    )
    (dest / "result.json").write_text(
        json.dumps(
            dict(
                model=args.model,
                split=split,
                displacements=len(sel),
                calibration_positions=5 * maximum,
                draws=5,
                largest_independent_n=maximum,
                source="same 64 WikiText entries; disjoint positions across five blocks; shared documents",
                semantics="unprojected AD-frozen",
                displacement_keys=[keys[k] for k in sel],
                blocks=[[coords[k] for k in block] for block in blocks],
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
