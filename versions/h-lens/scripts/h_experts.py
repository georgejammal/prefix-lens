"""Compare calibration curvature and Taylor remainder to fitted expert quality."""

import fcntl
import argparse, json, os, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.func import jvp, vmap
import jpp_cli as cli
from h_prepare import metadata
from hlens.graph import TransportGraph
from hlens.tuned import cache_positions
from workspace_lens import get_hf_model
from workspace_lens.fitting.condense_experts.expert_jacobians import ExpertJacobians
from workspace_lens.fitting.condense_experts.fitter import ExpertWeightingFitter
from workspace_lens.lrp.lrp import apply_lrp_rules_for_mode
from workspace_lens.routing.router import ActivationRouterCollection


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--positions", type=int, default=256)
    p.add_argument("--layer-indices", type=int, nargs="+")
    p.add_argument("--exhaustive", action="store_true")
    p.add_argument("--fill-documents", type=int, nargs=2, metavar=("FIRST", "LAST"))
    p.add_argument("--root", default="..")
    args = p.parse_args()
    t0 = time.monotonic()
    root = Path(args.root).resolve()
    tag = args.model.split("/")[-1]
    out = root / "artifacts" / tag
    dest = root / "results/P5" / tag
    if args.exhaustive:
        dest = dest / ("all-" + "-".join(map(str, args.layer_indices or range(7))))
    dest.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(5)
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.fill_documents:
        if not args.exhaustive or len(args.layer_indices or []) != 1:
            raise ValueError("document partitions require one exhaustive layer")
        start_doc, end_doc = args.fill_documents
        if not 0 <= start_doc <= end_doc < 64:
            raise ValueError("invalid document range")
    else:
        guard = (dest / "computation.lock").open("a")
        fcntl.flock(guard.fileno(), fcntl.LOCK_EX)
    if (dest / "result.json").exists():
        return
    model = get_hf_model(args.model, attn_implementation="sdpa")
    model._hf_model.eval().requires_grad_(False)
    means = torch.load(out / "means.pt", weights_only=True)
    layers = sorted(means)
    if args.layer_indices:
        layers = [layers[x] for x in args.layer_indices]
    experts = ExpertJacobians.load(str(out / "rlens_experts.pt"))
    router = ActivationRouterCollection.load(str(out / "router.pt"))
    all_items, selected, excluded = cli.load_items_and_exclusions(
        model,
        eval_data_dir="data/jlens/evaluations",
        correctness_csv=str(root / "results/R1" / tag / "correctness.csv"),
        hf_model_name=args.model,
        layers=layers,
        readout_max_seq_len=512,
        items_spec="fit:0",
    )
    expert_quality = {}
    if args.exhaustive:
        # Reuse the single-expert recalls measured in the original benchmark dtype and backend.
        reference = dest.parent / "expert-reference.csv"
        measured = pd.read_csv(
            reference if reference.exists() else dest.parent / "experts.csv"
        ).set_index(["layer", "cluster"])
        for l in layers:
            expert_quality[l] = [
                float(measured.loc[(l, k), "expert_recall"]) for k in range(8)
            ]
    else:
        resid = cli.readout_runner(
            model, layers=layers, max_seq_len=512
        ).record_residuals(
            all_items,
            cache_path=str(out / "all-residuals.pt"),
            hf_model_name=args.model,
        )
        fitter = ExpertWeightingFitter(
            model, experts, resid, excluded_token_ids=excluded
        )
        pairs, subset = fitter.fitting_pairs([x.name for x in selected])
        expert_quality = {}
        for l in layers:
            with torch.no_grad():
                logits, scores = fitter._layer_logits_and_single_expert_scores(
                    l, pairs, subset, pass_k=10
                )
                expert_quality[l] = scores.cpu().tolist()
                del logits
    weights = json.loads((out / "Jpp_weights.json").read_bytes())
    model._hf_model.set_attn_implementation("eager")
    model._hf_model.float()
    prompts = json.loads((root / "artifacts/prompts.json").read_bytes())[:64]
    ids = [model.encode(x, max_length=128) for x in prompts]
    allpos = [(i, s) for i, x in enumerate(ids) for s in range(16, x.shape[1] - 1)]
    rng = np.random.default_rng(5)
    chosen = (
        allpos
        if args.exhaustive
        else sorted(
            allpos[i]
            for i in rng.choice(
                len(allpos), size=min(len(allpos), args.positions), replace=False
            )
        )
    )
    if args.fill_documents:
        # Reverse document order keeps workers on opposite ends of the same deterministic pass.
        chosen = sorted(
            ((d, s) for d, s in chosen if start_doc <= d <= end_doc),
            key=lambda x: (-x[0], x[1]),
        )
    radii = {}
    if args.exhaustive:
        # Estimate a single probe radius per layer to avoid inflating the remainder at outlying positions.
        bank, _ = cache_positions(model, prompts, layers)
        radii = {
            l: float((bank[l].float() - means[l]).norm(dim=1).median()) for l in layers
        }
        del bank
    rows = []
    clusters = []
    gates = []
    partial = []
    shuffle_rng = np.random.default_rng(55)
    for l in layers:
        # A completed document is an independently repeatable FP32 checkpoint on the full pass.
        checkpoint = dest / f"layer-{l}-documents"
        if args.exhaustive:
            checkpoint.mkdir(exist_ok=True)
        last = -1
        for i, (doc, s) in enumerate(chosen):
            if args.exhaustive and doc != last:
                saved = checkpoint / f"{doc}.csv"
                if saved.exists():
                    restored = pd.read_csv(saved).to_dict("records")
                    if len(restored) != sum(d == doc for d, _ in chosen):
                        raise ValueError("partial document checkpoint")
                    rows.extend(restored)
                    last = doc
                    active = False
                else:
                    torch.manual_seed(5000000 + 1000 * l + doc)
                    active = True
                    doc_start = len(rows)
                if active:
                    g = TransportGraph(model, ids[doc], l)
                    last = doc
            if args.exhaustive and not active:
                continue
            if doc != last:
                g = TransportGraph(model, ids[doc], l)
                last = doc
            h = g.base[0, s]
            delta = (h - means[l].to(h)).norm()
            v = torch.randn_like(h)
            v = v / v.norm() * radii.get(l, delta)
            f = g.derivatives(s, "rlens")
            j = f.jvp(h, v)
            base = g.target[0, s:][g.keep[s:]].sum(0) if args.exhaustive else g.G(h, s)
            remainders = {
                a: float(
                    (g.G(h + a * v, s) - base - a * j).norm()
                    / (a * j.norm()).clamp_min(1e-12)
                )
                for a in (0.25, 1.0)
            }
            u, w = (2 * torch.randint(0, 2, (2, 4, h.numel()), device=h.device) - 1).to(
                h
            )
            with apply_lrp_rules_for_mode(model, "rlens"):

                def mixed(u, w):
                    return jvp(
                        lambda x: jvp(lambda z: g.G(z, s), (x,), (u,))[1], (h,), (w,)
                    )[1]

                kappa = float(vmap(mixed)(u, w).square().sum(1).mean())
            token = int(ids[doc][0, s])
            rows.append(
                dict(
                    layer=l,
                    doc=doc,
                    position=s,
                    token_id=token,
                    nonsemantic=token in excluded,
                    delta_norm=float(delta),
                    probe_norm=float(v.norm()),
                    cluster=int(router.assign(h[None], l)[0]),
                    kappa=kappa,
                    remainder=remainders[1.0],
                    remainder_quarter=remainders[0.25],
                )
            )
            if args.exhaustive and (i + 1 == len(chosen) or chosen[i + 1][0] != doc):
                temp = saved.with_suffix(f".{os.getpid()}.partial")
                pd.DataFrame(rows[doc_start:]).to_csv(temp, index=False)
                try:
                    os.link(temp, saved)
                except FileExistsError:
                    pass
                finally:
                    temp.unlink()
        if args.fill_documents:
            return
        frame = pd.DataFrame(rows)
        frame.to_csv(dest / "positions.csv.gz", index=False)
        gdf = frame[frame.layer == l]
        by = gdf.groupby("cluster").agg(
            kappa=("kappa", "mean"),
            remainder=("remainder", "mean"),
            sample_n=("kappa", "size"),
        )
        # An unobserved expert cannot support the weighting or the correlation.
        for k, record in by.iterrows():
            clusters.append(
                dict(
                    layer=l,
                    cluster=int(k),
                    **record.to_dict(),
                    expert_recall=expert_quality[l][int(k)],
                    fitted_weight=weights["by_layer"][str(l)]["weights_unit_l2"][
                        int(k)
                    ],
                )
            )
        part = pd.DataFrame(clusters)
        part = part[part.layer == l]

        def rho(x, y):
            a = pd.Series(x).rank().to_numpy()
            b = pd.Series(y).rank().to_numpy()
            return (
                float(np.corrcoef(a, b)[0, 1]) if min(a.std(), b.std()) > 0 else np.nan
            )

        cur = part.kappa.to_numpy()
        bad = -part.expert_recall.to_numpy()
        draws = shuffle_rng.integers(len(cur), size=(1000, len(cur)))
        vals = np.array([rho(cur[j], bad[j]) for j in draws])
        lo, hi = np.nanquantile(vals, [0.025, 0.975])
        gates.append(
            dict(layer=l, n_experts=len(cur), spearman=rho(cur, bad), lo=lo, hi=hi)
        )
        # Partial Spearman via residualizing both ranks on ranked covariates.
        cov = np.c_[
            np.ones(len(gdf)),
            gdf.delta_norm.rank(),
            gdf.position.rank(),
            gdf.nonsemantic.astype(float),
        ]

        def residual(v):
            return v - cov @ np.linalg.lstsq(cov, v, rcond=None)[0]

        x, y = (gdf[col].rank().to_numpy() for col in ["kappa", "remainder"])
        partial.append(
            dict(
                layer=l,
                kappa_remainder=rho(x, y),
                partial_r=float(np.corrcoef(residual(x), residual(y))[0, 1]),
            )
        )
        print("expert diagnostics", l, flush=True)
    c = pd.DataFrame(clusters)
    c.to_csv(dest / "experts.csv", index=False)
    gt = pd.DataFrame(gates)
    gt.to_csv(dest / "gate-layers.csv", index=False)
    pd.DataFrame(partial).to_csv(dest / "correlations.csv", index=False)
    (dest / "result.json").write_text(
        json.dumps(
            {
                **metadata(args.model, model, t0, args),
                "n_positions": len(chosen),
                "n_possible": len(allpos),
                "constant_probe_radius": radii,
                "gate_A_iii": bool(
                    ((gt.spearman >= 0.4) & (gt.lo > 0) & (gt.n_experts == 8)).sum()
                    > len(layers) // 2
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
