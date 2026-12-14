"""Estimate uncertainty of the calibrated vector from the independent calibration contributions."""

import argparse, json
from pathlib import Path
import pandas as pd
import torch
from torch.nn.functional import cosine_similarity


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--root", default="..")
    a = p.parse_args()
    root = Path(a.root).resolve()
    name = a.model.split("/")[-1]
    files = sorted(
        (root / "artifacts" / name / "contributions-fit-rlens").glob("point-*.pt")
    )
    if len(files) < 2:
        raise ValueError("SNR needs at least two calibration points")
    pieces = [torch.load(f, map_location="cpu", weights_only=True) for f in files]
    dest = root / "results/P4" / name
    dest.mkdir(exist_ok=True, parents=True)
    rng = torch.Generator().manual_seed(4)
    rows = []
    for l in sorted(pieces[0]["values"]):
        reference = torch.stack([x["values"][l] for x in pieces])
        for n in [x for x in [1, 2, 4, 8, 16, 32, 64, 128, 256] if x <= len(pieces)]:
            draws = torch.randint(len(pieces), (5, n), generator=rng)
            means = torch.stack([reference[d].mean(0) for d in draws])
            sigma = (means - means.mean(0)).square().sum(-1).mean(0).sqrt()
            signal = means.mean(0).norm(dim=-1)
            cos = cosine_similarity(means, reference.mean(0)[None, :, :], dim=-1).mean(
                0
            )
            for (task, item), snr, sim in zip(
                pieces[0]["keys"], signal / sigma.clamp_min(1e-12), cos, strict=True
            ):
                rows.append(
                    dict(
                        layer=l,
                        n=n,
                        eval=task,
                        item=item,
                        snr=float(snr),
                        cosine_to_full_empirical_mean=float(sim),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(dest / "raw.csv.gz", index=False)
    med = (
        df.groupby(["layer", "n"])[["snr", "cosine_to_full_empirical_mean"]]
        .median()
        .reset_index()
    )
    med.to_csv(dest / "medians.csv", index=False)
    (dest / "result.json").write_text(
        json.dumps(
            {
                "model": a.model,
                "calibration_points": len(files),
                "item_split": "fit:0",
                "seed": 4,
                "resamples": 5,
                "uncertainty": "resampling collected calibration points with replacement",
                "scope": "convergence relative to the empirical calibration pool",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
