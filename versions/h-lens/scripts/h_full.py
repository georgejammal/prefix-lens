"""Precompute the unprojected directional curvature of each item's displacement."""

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch
from torch.func import vmap
from torch.nn.attention import SDPBackend, sdpa_kernel
import jpp_cli as cli
from hlens.cache import readout_cache
from hlens.graph import TransportGraph
from h_prepare import metadata
from workspace_lens import get_hf_model
from workspace_lens.utils import get_position_mask_with_early_skips


def compute_batch(f, h, V, mode):
    def one(v):
        if mode == "rebuilt":
            # Fixed relative step; rebuilt rules are evaluated at both perturbations.
            eps = 0.005 * h.norm() / v.norm().clamp_min(1e-12)
            return f.d2_fd(h, v, eps)
        return f.d2(h, v)

    return vmap(one)(V) if len(V) > 1 else one(V[0])[None, :]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("split", choices=["fit", "held-out"])
    p.add_argument("--mode", choices=["rlens", "none", "rebuilt"], default="rlens")
    p.add_argument("--calibration", type=int, default=16)
    p.add_argument("--chunk", type=int, default=8)
    p.add_argument(
        "--fill-points",
        nargs=2,
        type=int,
        metavar=("START", "STOP"),
        help="Fill an independent range of calibration contributions for the 64-position response.",
    )
    p.add_argument("--root", default="..")
    args = p.parse_args()
    start = time.monotonic()
    root = Path(args.root).resolve()
    tag = args.model.split("/")[-1]
    out = root / "artifacts" / tag
    dest = root / "results" / "HFULL" / tag / args.split / args.mode
    if args.fill_points is not None:
        first, last = args.fill_points
        lower = {64: 16, 256: 64}.get(args.calibration)
        if (
            lower is None
            or not lower <= first < last <= args.calibration
            or args.mode != "rlens"
        ):
            raise ValueError("invalid supplementary calibration range")
        dest = (
            root
            / "results/E2"
            / tag
            / f"calibration-{args.calibration}/contractions"
            / f"{args.split}-{first}-{last}"
        )
    dest.mkdir(parents=True, exist_ok=True)
    if args.split == "held-out":
        lock = json.loads(
            (root / "results" / "selection" / tag / "locked.json").read_text()
        )
        if lock["model"] != args.model:
            raise ValueError("model lock mismatch")
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = get_hf_model(args.model, attn_implementation="sdpa")
    model._hf_model.eval().requires_grad_(False)
    layers = [i * model.n_layers // 8 for i in range(1, 8)]
    _, items, _ = cli.load_items_and_exclusions(
        model,
        eval_data_dir="data/jlens/evaluations",
        correctness_csv=str(root / "results/R1" / tag / "correctness.csv"),
        hf_model_name=args.model,
        layers=layers,
        readout_max_seq_len=512,
        items_spec=args.split + ":0",
    )
    runner = cli.readout_runner(model, layers=layers, max_seq_len=512)
    residuals = readout_cache(
        runner, items, out / (args.split + "-residuals.pt"), args.model
    )
    means = torch.load(out / "means.pt", weights_only=True)
    deltas = {
        l: (residuals.residuals_L_dict_PN[l] - means[l]).to(model.input_device)
        for l in layers
    }
    model._hf_model.set_attn_implementation("eager")
    model._hf_model.float()
    prompts = json.loads((root / "artifacts/prompts.json").read_bytes())[:64]
    ids = [model.encode(s, max_length=128) for s in prompts]
    positions = [
        (i, s)
        for i, token in enumerate(ids)
        for s in torch.where(get_position_mask_with_early_skips(token.shape[1], 16))[
            0
        ].tolist()
    ]
    order = torch.randperm(
        len(positions), generator=torch.Generator().manual_seed(0)
    ).tolist()
    chosen = [positions[i] for i in order[: args.calibration]]
    if args.fill_points and args.calibration == 256:
        original = torch.load(
            out / f"contributions-{args.split}-rlens/point-000.pt", weights_only=True
        )
        doc, position = chosen[0]
        assert (
            tuple(original["point"]) == (doc, position)
            and list(map(tuple, original["keys"])) == residuals.item_keys
        )
        check = []
        for layer in (layers[0], layers[len(layers) // 2], layers[-1]):
            graph = TransportGraph(model, ids[doc], layer)
            deriv = graph.derivatives(position, "rlens")
            actual = compute_batch(
                deriv, graph.base[0, position], deltas[layer][:8], "rlens"
            ).cpu()
            reference = original["values"][layer][:8]
            relative = (actual - reference).norm(dim=-1) / reference.norm(
                dim=-1
            ).clamp_min(1e-10)
            check.append(
                dict(
                    layer=layer,
                    max_relative=float(relative.max()),
                    median_relative=float(relative.median()),
                )
            )
        (dest / "backend-guard.json").write_text(
            json.dumps(
                dict(gpu=torch.cuda.get_device_name(), comparison=check, limit=1e-4),
                indent=2,
            )
        )
        if not all(row["max_relative"] <= 1e-4 for row in check):
            raise ValueError(
                "supplemental device contractions differ from original L40S values"
            )
    totals = {l: torch.zeros_like(deltas[l], device="cpu") for l in layers}
    scans = []
    chunk = args.chunk
    contribution_dir = out / f"contributions-{args.split}-{args.mode}"
    contribution_dir.mkdir(exist_ok=True)
    existing_times = dest / "timing.csv"
    if existing_times.exists():
        scans = pd.read_csv(existing_times).to_dict("records")
    with sdpa_kernel(SDPBackend.MATH):
        for i, (prompt, s) in enumerate(chosen):
            if args.fill_points is not None and not first <= i < last:
                continue
            piece = contribution_dir / f"point-{i:03}.pt"
            cached = None
            if piece.exists():
                cached = torch.load(piece, weights_only=True)
                if list(map(tuple, cached["keys"])) != residuals.item_keys or tuple(
                    cached["point"]
                ) != (prompt, s):
                    raise RuntimeError(
                        "saved curvature contribution has changed identities"
                    )
            contribution = {}
            for l in layers:
                if cached is not None:
                    totals[l] += cached["values"][l]
                    continue
                part = torch.empty_like(totals[l])
                g = TransportGraph(model, ids[prompt], l)
                h = g.base[0, s]
                f = g.derivatives(s, "none" if args.mode == "none" else "rlens")
                t0 = time.monotonic()
                idx = 0
                while idx < len(items):
                    vectors = deltas[l][idx : idx + chunk]
                    try:
                        values = compute_batch(f, h, vectors, args.mode).cpu()
                    except torch.OutOfMemoryError:
                        if chunk == 1:
                            raise
                        chunk = max(1, chunk // 2)
                        torch.cuda.empty_cache()
                        continue
                    if not torch.isfinite(values).all():
                        raise FloatingPointError("nonfinite directional curvature")
                    part[idx : idx + len(vectors)] = values
                    idx += len(vectors)
                totals[l] += part
                contribution[l] = part
                scans.append(
                    dict(
                        cal=i,
                        prompt=prompt,
                        position=s,
                        layer=l,
                        items=len(items),
                        seconds=time.monotonic() - t0,
                        chunk=chunk,
                    )
                )
            if cached is None:
                torch.save(
                    dict(
                        point=(prompt, s), keys=residuals.item_keys, values=contribution
                    ),
                    piece.with_suffix(".partial"),
                )
                piece.with_suffix(".partial").replace(piece)
            if args.fill_points is not None:
                pd.DataFrame(scans).to_csv(dest / "timing.csv", index=False)
                print("completed supplemental point", i, flush=True)
                continue
            if i + 1 in {1, 2, 4, 8, 16, 32, 64, 128, 256, args.calibration}:
                file = out / f"full-{args.split}-{args.mode}-n{i + 1}.pt"
                torch.save(
                    dict(
                        model=args.model,
                        item_keys=residuals.item_keys,
                        mode=args.mode,
                        n=i + 1,
                        points=chosen[: i + 1],
                        values={l: t / (i + 1) for l, t in totals.items()},
                    ),
                    file.with_suffix(".partial"),
                )
                file.with_suffix(".partial").replace(file)
                pd.DataFrame(scans).to_csv(dest / "timing.csv", index=False)
                print(
                    "full curvature calibrated",
                    i + 1,
                    "points",
                    len(items),
                    "items",
                    flush=True,
                )
    completed_points = chosen[first:last] if args.fill_points is not None else chosen
    (dest / "result.json").write_text(
        json.dumps(
            {
                **metadata(args.model, model, start, args),
                "points": completed_points,
                "items": len(items),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
