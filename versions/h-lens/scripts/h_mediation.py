"""Held-out-document prediction of local sensitivities from residual displacements."""

import argparse
import fcntl
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.func import vmap
import jpp_cli as cli
from h_prepare import metadata
from hlens.graph import TransportGraph
from lens_evals.readout_evals.readout_eval_items import item_candidate_token_ids
from workspace_lens import get_hf_model
from workspace_lens.utils import get_unembed_matrix, load_lens_file, vocab_size_of


def ridge_predict(X, Y, tr, te, reg=0.1):
    xm = X[tr].mean(0)
    ym = Y[tr].mean(0)
    x = X[tr] - xm
    scale = (x.square().sum(1).mean()).clamp_min(1e-12)
    # Dual form avoids estimating a dense d-by-d regression when there are fewer examples.
    gram = x @ x.T
    alpha = torch.linalg.solve(
        gram + reg * scale * torch.eye(len(tr), device=X.device), Y[tr] - ym
    )
    return (X[te] - xm) @ x.T @ alpha + ym


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--pairs", type=int, default=256)
    p.add_argument("--pilot-copy", action="store_true")
    p.add_argument("--layer-indices", type=int, nargs="+")
    p.add_argument("--random", type=int)
    p.add_argument("--extended", action="store_true")
    p.add_argument("--per-kind", type=int, default=2)
    p.add_argument("--root", default="..")
    args = p.parse_args()
    t0 = time.monotonic()
    root = Path(args.root).resolve()
    tag = args.model.split("/")[-1]
    out = root / "artifacts" / tag
    dest = root / "results/P3" / tag
    if args.extended:
        dest = dest / ("extended-" + "-".join(map(str, args.layer_indices or range(7))))
    elif args.pilot_copy:
        dest = dest / "pilot-archive"
    dest.mkdir(parents=True, exist_ok=True)
    guard = (dest / "stage.lock").open("a")
    fcntl.flock(guard.fileno(), fcntl.LOCK_EX)
    if (dest / "result.json").exists() and (dest / "raw.csv").exists():
        return
    torch.manual_seed(31)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = get_hf_model(args.model, attn_implementation="eager")
    model._hf_model.float().eval().requires_grad_(False)
    layers = [i * model.n_layers // 8 for i in range(1, 8)]
    if args.layer_indices:
        layers = [layers[i] for i in args.layer_indices]
    means = torch.load(out / "means.pt", weights_only=True)
    pooled = load_lens_file(str(out / "R.pt"), hf_model_name=args.model)
    _, fit, _ = cli.load_items_and_exclusions(
        model,
        eval_data_dir="data/jlens/evaluations",
        correctness_csv=str(root / "results/R1" / tag / "correctness.csv"),
        hf_model_name=args.model,
        layers=layers,
        readout_max_seq_len=512,
        items_spec="fit:0",
    )
    toks = sorted(
        {v for x in fit for v in item_candidate_token_ids(model.tokenizer, x)}
    )
    rng = np.random.default_rng(31)
    tokens = rng.choice(toks, size=args.per_kind, replace=False).tolist()
    texts = json.loads((root / "artifacts/prompts.json").read_bytes())
    ids = [model.encode(text, max_length=128) for text in texts[:64]]
    token_counts = torch.bincount(
        torch.cat([x[0] for x in ids]).cpu(), minlength=vocab_size_of(model)
    )
    coords = [(i, s) for i, x in enumerate(ids) for s in range(16, x.shape[1] - 1)]
    chosen = [
        coords[i] for i in rng.choice(len(coords), size=args.pairs, replace=False)
    ]
    chosen = sorted(chosen)
    docs = np.array([d for d, s in chosen])
    held = set(rng.choice(64, 13, replace=False))
    train = np.where([d not in held for d in docs])[0]
    test = np.where([d in held for d in docs])[0]
    rows = []
    uncertainty = []
    for l in layers:
        W = pooled.jacobians_L_dict_FN[l].to(model.input_device)
        directions = F.normalize(
            torch.cat(
                [
                    get_unembed_matrix(model)[tokens].float() @ W,
                    torch.randn(
                        args.random or args.per_kind, W.shape[1], device=W.device
                    ),
                ]
            ),
            dim=1,
        )
        xs = []
        ys = []
        zs = []
        last_doc = -1
        evidence = {}
        for i, (d, s) in enumerate(chosen):
            if d != last_doc:
                graph = TransportGraph(model, ids[d], l)
                last_doc = d
            h = graph.base[0, s]
            xs.append(h - means[l].to(h))
            zs.append(
                [s / 128, float(np.log1p(token_counts[int(ids[d][0, s])].item()))]
            )
            for mode in ("rlens", "none"):
                f = graph.derivatives(s, mode)
                evidence.setdefault(mode, []).append(
                    torch.cat(
                        [
                            vmap(lambda u: f.jvp(h, u))(chunk)
                            for chunk in directions.split(8)
                        ]
                    )
                )
        X = torch.stack(xs)
        Z = torch.tensor(zs, device=X.device)
        Z = (Z - Z[train].mean(0)) / Z[train].std(0).clamp_min(1e-6)
        for mode, observations in evidence.items():
            obs = torch.stack(observations)
            for j in range(len(directions)):
                Y = obs[:, j]
                avg = Y.mean(0)
                mean_train = Y[train].mean(0)
                denom = (Y[test] - mean_train).square().sum()
                perm = torch.arange(len(X), device=X.device)
                perm[train] = torch.as_tensor(rng.permutation(train), device=X.device)
                perm[test] = torch.as_tensor(rng.permutation(test), device=X.device)
                record = dict(
                    layer=l,
                    mode=mode,
                    direction="token" if j < len(tokens) else "random",
                    token_id=tokens[j] if j < len(tokens) else None,
                    probe_index=j,
                    cancellation_ratio=float(avg.norm() / Y.norm(dim=1).mean()),
                    flip_fraction=float(((Y @ avg) < 0).float().mean()),
                )
                for name, feat in [
                    ("delta", X),
                    ("shuffled", X[perm]),
                    ("position_frequency", Z),
                ]:
                    pred = ridge_predict(feat, Y, train, test)
                    num = (Y[test] - pred).square().sum(dim=1).cpu().numpy()
                    den = (Y[test] - mean_train).square().sum(dim=1).cpu().numpy()
                    record[name + "_r2"] = float(1 - num.sum() / max(den.sum(), 1e-20))
                    if args.extended:
                        for doc in np.unique(docs[test]):
                            use = docs[test] == doc
                            uncertainty.append(
                                dict(
                                    layer=l,
                                    mode=mode,
                                    direction=record["direction"],
                                    probe_index=j,
                                    feature=name,
                                    doc=int(doc),
                                    sse=float(num[use].sum()),
                                    sst=float(den[use].sum()),
                                )
                            )
                rows.append(record)
            del obs
        pd.DataFrame(rows).to_csv(dest / "raw.csv", index=False)
        if uncertainty:
            pd.DataFrame(uncertainty).to_csv(
                dest / "document-errors.csv.gz", index=False
            )
        print("completed mediation", l, flush=True)
    vals = (
        pd.DataFrame(rows)
        .query('mode=="rlens" and direction=="token"')
        .groupby("layer")
        .delta_r2.mean()
    )
    (dest / "result.json").write_text(
        json.dumps(
            {
                **metadata(args.model, model, t0, args),
                "pairs": len(chosen),
                "test_pairs": len(test),
                "held_out_calibration_documents": sorted(map(int, held)),
                "gate_A_ii": bool((vals >= 0.05).sum() > len(layers) // 2),
                "fit_token_ids": tokens,
                "ridge_regularization": 0.1,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
