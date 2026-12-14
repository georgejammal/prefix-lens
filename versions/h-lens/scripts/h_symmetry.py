"""Measure bilinear symmetry on 200 independent direction pairs per source block."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from hlens.graph import TransportGraph
from workspace_lens import get_hf_model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    args = p.parse_args()
    root = Path("..").resolve()
    tag = args.model.split("/")[-1]
    dest = root / "results/V6" / tag
    dest.mkdir(exist_ok=True, parents=True)
    model = get_hf_model(args.model, attn_implementation="eager")
    model._hf_model.float().eval().requires_grad_(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    docs = json.loads((root / "artifacts/prompts.json").read_text())[:64]
    ids = [model.encode(t, max_length=128) for t in docs]
    rng = np.random.default_rng(91)
    coords = [(i, s) for i, x in enumerate(ids) for s in range(16, x.shape[1] - 1)]
    sample = sorted(coords[k] for k in rng.choice(len(coords), 200, replace=False))
    path = dest / "200-pair-trials.csv"
    records = pd.read_csv(path).to_dict("records") if path.exists() else []
    for layer in (i * model.n_layers // 8 for i in range(1, 8)):
        if sum(r["layer"] == layer for r in records) == 200:
            continue
        prev = None
        for i, (doc, s) in enumerate(sample):
            if doc != prev:
                g = TransportGraph(model, ids[doc], layer)
                prev = doc
            h = g.base[0, s]
            gen = torch.Generator(device=h.device).manual_seed(
                1223 + i * model.n_layers + layer
            )
            u, v, cot = torch.randn(3, h.numel(), device=h.device, generator=gen)
            u = u / u.norm() * h.norm()
            v = v / v.norm() * h.norm()
            cot = cot / cot.norm()
            row = dict(layer=layer, doc=doc, position=s)
            for label in ["plain", "frozen", "rebuilt"]:
                f = g.derivatives(s, "none" if label == "plain" else "rlens")

                def directional(d):
                    return (
                        f.rebuilt_gradient_direction(h, d, cot, 0.003)
                        if label == "rebuilt"
                        else f.hvp(h, d, cot)
                    )

                hu, hv = directional(u), directional(v)
                a, b = u @ hv, v @ hu
                row[label + "_uv"] = float(a)
                row[label + "_vu"] = float(b)
                row[label + "_normalized_asym"] = float(
                    (a - b).abs()
                    / torch.maximum(
                        u.norm() * hv.norm(), v.norm() * hu.norm()
                    ).clamp_min(1e-20)
                )
            records.append(row)
        pd.DataFrame(records).to_csv(path, index=False)
        print("completed symmetry", layer, flush=True)
    data = pd.DataFrame(records)
    data.groupby("layer")[[k for k in data if k.endswith("_asym")]].median().to_csv(
        dest / "200-pair-medians.csv"
    )
    (dest / "200-pair-result.json").write_text(
        json.dumps(
            dict(
                model=args.model,
                n=200,
                per_block=True,
                seed=91,
                normalization="absolute bilinear discrepancy divided by max(||u|| ||H v||, ||v|| ||H u||)",
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
