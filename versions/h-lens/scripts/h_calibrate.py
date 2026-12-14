"""Fit a projected Taylor correction using only the first 64 WikiText prompts."""

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch
from torch.func import jvp, vmap
from torch.nn.attention import SDPBackend, sdpa_kernel
from hlens.graph import TransportGraph
from hlens.tuned import cache_positions
from h_prepare import metadata, pinned_revision
from workspace_lens import get_hf_model
from workspace_lens.lrp.lrp import apply_lrp_rules_for_mode
from workspace_lens.routing.router import ActivationRouterCollection


def projected_tensor(graph, s, basis, mode, chunk):
    r = basis.shape[1]
    h = graph.base[0, s]
    f = lambda h: graph.G(h, s)
    a, b = torch.triu_indices(r, r, device=h.device)
    with apply_lrp_rules_for_mode(graph.model, mode):

        def mixed(u, v):
            return jvp(lambda x: jvp(f, (x,), (u,))[1], (h,), (v,))[1]

        blocks = []
        # No labels, readout item or test direction enter calibration.
        for ia, ib in zip(a.split(chunk), b.split(chunk), strict=True):
            if len(ia) == 1:
                blocks.append(mixed(basis[:, ia[0]], basis[:, ib[0]])[None, :])
            else:
                blocks.append(vmap(mixed)(basis.T[ia], basis.T[ib]))
    values = torch.cat(blocks).float()
    output = values.new_empty(r, r, len(h))
    output[a, b] = values
    output[b, a] = values
    return output


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--rank", type=int, default=4)
    p.add_argument("--calibration", type=int, default=16)
    p.add_argument("--chunk", type=int, default=2)
    p.add_argument("--mode", choices=["rlens", "none"], default="rlens")
    p.add_argument("--root", default="..")
    args = p.parse_args()
    start = time.monotonic()
    root = Path(args.root).resolve()
    tag = args.model.split("/")[-1]
    out = root / "artifacts" / tag
    results = root / "results" / "HC" / tag / args.mode
    results.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = get_hf_model(args.model, attn_implementation="eager")
    model._hf_model.float().eval().requires_grad_(False)
    layers = [i * model.n_layers // 8 for i in range(1, 8)]
    prompts = json.loads((root / "artifacts/prompts.json").read_bytes())[:64]
    router = ActivationRouterCollection.load(str(out / "router.pt"))
    bases = {
        l: router.layer_routers_L_dict[l]
        .pca_components_ND[:, : args.rank]
        .float()
        .to(model.input_device)
        .contiguous()
        for l in layers
    }
    # Means use the bf16 fit model if available. Fall back to a declared fp32 calibration mean.
    stored = out / "means.pt"
    train, identities = cache_positions(model, prompts, layers)
    means = (
        torch.load(stored, weights_only=True)
        if stored.exists()
        else {l: train[l].float().mean(0) for l in layers}
    )
    thresholds = {
        l: float((train[l] - means[l]).norm(dim=1).quantile(0.9)) for l in layers
    }
    torch.save(train[model.n_layers - 1].float().mean(0), out / "mean-final-fp32.pt")
    del train
    rng = torch.Generator().manual_seed(0)
    positions = [
        (i, p)
        for i, identity in enumerate(identities)
        for p in range(16, 16 + identity["kept"])
    ]
    indices = torch.randperm(len(positions), generator=rng).tolist()[: args.calibration]
    chosen = [positions[i] for i in indices]
    scans = []
    curves = {l: 0 for l in layers}
    with sdpa_kernel(SDPBackend.MATH):
        for i, (prompt, s) in enumerate(chosen):
            ids = model.encode(prompts[prompt], max_length=128)
            for l in layers:
                graph = TransportGraph(model, ids, l)
                replay = float((graph.suffix(graph.base) - graph.target).abs().max())
                if replay > 1e-5:
                    raise RuntimeError(f"suffix replay error {replay}")
                torch.cuda.synchronize()
                t0 = time.monotonic()
                tensor = projected_tensor(graph, s, bases[l], args.mode, args.chunk)
                if not torch.isfinite(tensor).all():
                    raise FloatingPointError("nonfinite curvature")
                curves[l] = curves[l] + tensor.cpu()
                scans.append(
                    dict(
                        cal=i,
                        prompt=prompt,
                        position=s,
                        layer=l,
                        replay_absmax=replay,
                        tensor_norm=float(tensor.norm()),
                        seconds=time.monotonic() - t0,
                    )
                )
            if i + 1 in {1, 4, 8, 16, 32, 64, 256, args.calibration}:
                payload = dict(
                    model=args.model,
                    revision=pinned_revision(args.model, model),
                    semantics=args.mode,
                    rank=args.rank,
                    n=i + 1,
                    points=chosen[: i + 1],
                    bases={l: b.cpu() for l, b in bases.items()},
                    tensors={l: t / (i + 1) for l, t in curves.items()},
                    means=means,
                    thresholds=thresholds,
                )
                torch.save(
                    payload, out / f"curvature-{args.mode}-r{args.rank}-n{i + 1}.pt"
                )
                pd.DataFrame(scans).to_csv(results / "timing.csv", index=False)
                print("calibrated", i + 1, flush=True)
    (results / "result.json").write_text(
        json.dumps(
            {
                **metadata(args.model, model, start, args),
                "points": chosen,
                "means_origin": "bf16 fitted positions"
                if stored.exists()
                else "fp32 calibrated positions",
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
