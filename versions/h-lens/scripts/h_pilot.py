"""Pilot the Taylor prediction and its corpus-averaged approximation on unseen WikiText positions."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from h_full import compute_batch
from h_prepare import metadata
from hlens.graph import TransportGraph
from workspace_lens import get_hf_model
from workspace_lens.utils import load_lens_file


def metrics(y, truth):
    error = (y - truth).norm(dim=-1) / truth.norm(dim=-1).clamp_min(1e-12)
    return error.cpu().tolist(), F.cosine_similarity(y, truth, dim=-1).cpu().tolist()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--pairs", type=int, default=300)
    p.add_argument("--cal", type=int, default=4)
    p.add_argument("--chunk", type=int, default=8)
    p.add_argument("--root", default="..")
    args = p.parse_args()
    start = time.monotonic()
    root = Path(args.root).resolve()
    name = args.model.split("/")[-1]
    dest = root / "results/P1" / name
    dest.mkdir(parents=True, exist_ok=True)
    out = root / "artifacts" / name
    torch.manual_seed(41)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = get_hf_model(args.model, attn_implementation="eager")
    model._hf_model.float().eval().requires_grad_(False)
    means = torch.load(out / "means.pt", weights_only=True)
    pooled = load_lens_file(str(out / "R.pt"), hf_model_name=args.model)
    pooled.move_parameters_to_device(model.input_device)
    layers = sorted(means)
    texts = json.loads((root / "artifacts/prompts.json").read_bytes())
    # The first 64 constitute calibration. Pilot outcomes use fresh documents 73..1000.
    # Treat a document as one sampling unit so repeated positions do not inflate precision.
    rng = np.random.default_rng(41)
    idx = rng.choice(np.arange(72, 1000), size=args.pairs, replace=False)
    pilot = []
    for doc in idx:
        ids = model.encode(texts[doc], max_length=128)
        s = int(rng.integers(16, ids.shape[1] - 1))
        pilot.append((int(doc), ids, s))
    cal = []
    for doc in rng.choice(64, size=args.cal, replace=False):
        ids = model.encode(texts[doc], max_length=128)
        s = int(rng.integers(16, ids.shape[1] - 1))
        cal.append((int(doc), ids, s))
    rows = []
    diagnostics = []
    for l in layers:
        vectors = []
        local_j = []
        local_h = []
        targets = {a: [] for a in [0.25, 0.5, 1.0]}
        for doc, ids, s in pilot:
            graph = TransportGraph(model, ids, l)
            h = graph.base[0, s]
            v = means[l].to(h) - h
            f = graph.derivatives(s)
            vectors.append(v)
            local_j.append(f.jvp(h, v))
            local_h.append(f.d2(h, v))
            ref = graph.G(h, s)
            for a in targets:
                targets[a].append(graph.G(h + a * v, s) - ref)
            diagnostics.append(
                dict(
                    doc=doc,
                    position=s,
                    layer=l,
                    norm_delta=float(v.norm()),
                    norm_h=float(h.norm()),
                    ratio=float(v.norm() / h.norm()),
                )
            )
        V = torch.stack(vectors)
        j = torch.stack(local_j)
        second = torch.stack(local_h)
        average = {}
        for mode in ("none", "rlens"):
            total = torch.zeros_like(V)
            for doc, ids, s in cal:
                graph = TransportGraph(model, ids, l)
                f = graph.derivatives(s, mode)
                h = graph.base[0, s]
                total += torch.cat(
                    [compute_batch(f, h, chunk, mode) for chunk in V.split(args.chunk)]
                )
            average[mode] = total / len(cal)
        linear = pooled.transport(V, l)
        order = V.norm(dim=-1).argsort()
        donor = torch.empty_like(order)
        donor[order] = order.roll(-1)
        shuffled = (
            average["rlens"][donor]
            * (V.norm(dim=-1) / V[donor].norm(dim=-1).clamp_min(1e-12)).square()[
                :, None
            ]
        )
        for a, truth in targets.items():
            truth = torch.stack(truth)
            variants = {
                "pooled_R": a * linear,
                "local_true_J": a * j,
                "local_true_second": a * j + 0.5 * a * a * second,
                "avg_true": a * linear + 0.5 * a * a * average["none"],
                "avg_frozen": a * linear + 0.5 * a * a * average["rlens"],
                "shuffled": a * linear + 0.5 * a * a * shuffled,
            }
            for variant, y in variants.items():
                errors, cos = metrics(y, truth)
                rows.extend(
                    dict(
                        doc=doc,
                        position=s,
                        layer=l,
                        alpha=a,
                        variant=variant,
                        relative_error=e,
                        cosine=c,
                    )
                    for (doc, _, s), e, c in zip(pilot, errors, cos, strict=True)
                )
        data = pd.DataFrame(rows)
        data.to_csv(dest / "raw.csv.gz", index=False)
        table = (
            data.groupby(["layer", "alpha", "variant"])[["relative_error", "cosine"]]
            .median()
            .reset_index()
        )
        table.to_csv(dest / "medians.csv", index=False)
        print("completed P1 layer", l, "of", layers, flush=True)
    wide = table[table.alpha == 1].pivot(
        index="layer", columns="variant", values="relative_error"
    )
    positive = (wide.pooled_R - wide.avg_frozen >= 0.05) & (
        wide.avg_frozen < wide.shuffled
    )
    # Bootstrap documents within a layer, retaining the pairing across variants.
    draws_rng = np.random.default_rng(41)
    cis = []
    for layer, g in data[(data.alpha == 1)].groupby("layer"):
        vals = g.pivot(index="doc", columns="variant", values="relative_error")
        draws = draws_rng.integers(len(vals), size=(2000, len(vals)))
        for variant in ("avg_frozen", "avg_true", "local_true_second"):
            base = "local_true_J" if variant == "local_true_second" else "pooled_R"
            dif = np.median(vals[base].to_numpy()[draws], axis=1) - np.median(
                vals[variant].to_numpy()[draws], axis=1
            )
            lo, hi = np.quantile(dif, [0.025, 0.975])
            cis.append(
                dict(
                    layer=layer,
                    variant=variant,
                    base=base,
                    median_reduction=np.median(vals[base]) - np.median(vals[variant]),
                    lo=lo,
                    hi=hi,
                )
            )
    pd.DataFrame(cis).to_csv(dest / "paired-intervals.csv", index=False)
    (dest / "result.json").write_text(
        json.dumps(
            {
                **metadata(args.model, model, start, args),
                "n_pairs": len(pilot),
                "calibration": [[d, s] for d, _, s in cal],
                "gate_A_i": bool(positive.sum() > len(layers) // 2),
                "passing_layers": list(map(int, positive.index[positive])),
            },
            indent=2,
        )
    )
    p6 = root / "results/P6" / name
    p6.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(diagnostics).to_csv(p6 / "norms.csv", index=False)
    (p6 / "result.json").write_text(
        json.dumps(
            {
                "pairs": len(pilot),
                "layers": layers,
                "scope": "displacement-to-residual norm ratios on P1 pilot positions",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
