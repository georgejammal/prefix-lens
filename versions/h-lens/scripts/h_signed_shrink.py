"""Test signed curvature shrinkage and a larger published expert-count control."""

import argparse, fcntl, gc, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import jpp_cli as cli
from h_bootstrap import summarize
from h_score import CachedCorrection, quadratic
from hlens.cache import readout_cache
from hlens.tuned import cache_positions
from lens_evals.readout_evals.readout_evals import ReadoutEvalRunner
from lens_evals.readout_evals.readout_eval_scoring import pass_at_k_over_layers
from workspace_lens import get_hf_model
from workspace_lens.fitting.condense_experts.expert_jacobians import ExpertJacobians
from workspace_lens.routing.router import ActivationRouterCollection
from workspace_lens.utils import load_lens_file, get_position_mask_with_early_skips


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    args = p.parse_args()
    root = Path("..").resolve()
    tag = args.model.split("/")[-1]
    out = root / "artifacts" / tag
    dest = root / "results/signed-curvature" / tag
    dest.mkdir(parents=True, exist_ok=True)
    guard = (dest / "run.lock").open("a")
    fcntl.flock(guard.fileno(), fcntl.LOCK_EX)
    if (dest / "result.json").exists():
        return
    widths = [8] if tag.endswith("Base") else [8, 32]
    directories = {8: out, 32: root / "artifacts/K32-study/artifacts" / tag}
    layers = sorted(torch.load(out / "means.pt", weights_only=True))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    texts = json.loads((root / "artifacts/prompts.json").read_text())[:16]
    reference = get_hf_model(args.model, attn_implementation="eager")
    reference._hf_model.float().eval().requires_grad_(False)
    bank, hashes = cache_positions(reference, texts, layers)
    positions = [
        (doc, s)
        for doc, text in enumerate(texts)
        for s in torch.where(
            get_position_mask_with_early_skips(
                reference.encode(text, max_length=128).shape[1], 16
            )
        )[0].tolist()
    ]
    assert len(positions) == sum(h["kept"] for h in hashes)
    evidence = {}
    for l in layers:
        base = (
            root
            / "results/P5"
            / tag
            / f"all-{layers.index(l)}"
            / f"layer-{l}-documents"
        )
        frame = (
            pd.concat([pd.read_csv(base / f"{i}.csv") for i in range(16)])
            .sort_values(["doc", "position"])
            .reset_index(drop=True)
        )
        assert list(zip(frame.doc, frame.position)) == positions and len(
            bank[l]
        ) == len(positions)
        evidence[l] = frame
    measures = []
    for width in widths:
        router = ActivationRouterCollection.load(str(directories[width] / "router.pt"))
        for l, frame in evidence.items():
            if width == 8:
                # Use exactly the assignment measured together with the curvature on its FP32 backend.
                cluster = frame.cluster.to_numpy()
            else:
                cluster = (
                    router.assign(bank[l].to(reference.input_device), l).cpu().numpy()
                )
            grouped = (
                pd.DataFrame(dict(kappa=frame.kappa, cluster=cluster))
                .groupby("cluster")
                .kappa
            )
            num = grouped.count().reindex(range(width), fill_value=0)
            sums = grouped.sum().reindex(range(width), fill_value=0)
            values = (sums + 16 * frame.kappa.mean()) / (num + 16)
            for j, v in values.items():
                measures.append(
                    dict(
                        width=width,
                        layer=l,
                        cluster=j,
                        positions=int(num[j]),
                        smoothed_kappa=float(v),
                    )
                )
    pd.DataFrame(measures).to_csv(dest / "calibration-expert-means.csv", index=False)
    del reference, bank, router
    gc.collect()
    torch.cuda.empty_cache()
    model = get_hf_model(args.model, attn_implementation="sdpa")
    model._hf_model.eval().requires_grad_(False)

    def items(split):
        return cli.load_items_and_exclusions(
            model,
            eval_data_dir="data/jlens/evaluations",
            correctness_csv=str(root / "results/R1" / tag / "correctness.csv"),
            hf_model_name=args.model,
            layers=layers,
            readout_max_seq_len=512,
            items_spec=split + ":0",
        )

    _, fit, ex = items("fit")
    baselines = {
        k: load_lens_file(str(directories[k] / "Jpp.pt"), hf_model_name=args.model)
        for k in widths
    }
    selected = {}
    methods = {"Jpp": baselines[8]}
    if 32 in widths:
        methods["Jpp_K32"] = baselines[32]
    lockfile = dest / "settings-locked.json"
    lock = json.loads(lockfile.read_text()) if lockfile.exists() else {}
    values = pd.DataFrame(measures)
    support = []
    for k in widths:
        experts = ExpertJacobians.load(str(directories[k] / "rlens_experts.pt"))
        w = json.loads((directories[k] / "Jpp_weights.json").read_text())["by_layer"]
        for l in layers:
            for j, (n, fallback) in enumerate(
                zip(
                    experts.position_counts_L_dict_E[l],
                    experts.fallback_L_dict_Bool_E[l],
                    strict=True,
                )
            ):
                support.append(
                    dict(
                        width=k,
                        layer=l,
                        expert=j,
                        positions=int(n),
                        pooled_fallback=bool(fallback),
                        signed_weight=w[str(l)]["weights_unit_l2"][j],
                    )
                )
        pd.DataFrame(support).to_csv(dest / "fitted-expert-support.csv", index=False)
        energy = {
            l: values[(values.width == k) & (values.layer == l)]
            .sort_values("cluster")
            .smoothed_kappa.to_numpy()
            for l in layers
        }

        def new_lens(lam, permuted=False, experts=experts):
            if lam == 0:
                return baselines[k]
            weight = {}
            for l in layers:
                x = energy[l]
                if permuted:
                    x = np.random.default_rng(29000 + 100 * k + l).permutation(x)
                signed = torch.tensor(w[str(l)]["weights_unit_l2"], dtype=torch.float32)
                adjusted = signed / (
                    1 + lam * torch.tensor(x / np.median(x), dtype=torch.float32)
                )
                weight[l] = adjusted / adjusted.norm()
                if not torch.isfinite(weight[l]).all() or not torch.equal(
                    signed.sign(), weight[l].sign()
                ):
                    raise ValueError("invalid signed expert weights")
            return experts.combine(
                weight, checkpoint_name=f"signed_{k}_{lam}_{int(permuted)}"
            )

        opts = [0.0, 0.1, 0.3, 1.0, 3.0]
        if str(k) not in lock:
            candidates = {str(v): new_lens(v) for v in opts}
            ranks = ReadoutEvalRunner(
                model, candidates, layers=layers, max_seq_len=512, excluded_token_ids=ex
            ).run(fit)
            ranks.to_csv(dest / f"fit-ranks-K{k}.csv.gz", index=False)
            g = pass_at_k_over_layers(ranks, [10])
            g.to_csv(dest / f"fit-scores-K{k}.csv", index=False)
            s = g.query('eval=="macro"').set_index("lens").pass_at_k
            lam = min(opts, key=lambda v: (-s[str(v)], v))
            del candidates, ranks
        else:
            lam = lock[str(k)]
        selected[str(k)] = lam
        methods[f"Shrink_K{k}"] = new_lens(lam)
        methods[f"Permuted_K{k}"] = new_lens(lam, True)
        del new_lens, experts
        gc.collect()
        torch.cuda.empty_cache()
    if not lockfile.exists():
        with lockfile.open("x") as f:
            json.dump(selected, f, indent=2)
    assert json.loads(lockfile.read_text()) == selected
    _, held, ex = items("held-out")
    if {(i.eval_slug, i.name) for i in fit} & {(i.eval_slug, i.name) for i in held}:
        raise ValueError("split overlap")
    if 32 in widths:
        cache = readout_cache(
            cli.readout_runner(model, layers=layers, max_seq_len=512),
            held,
            out / "held-out-residuals.pt",
            args.model,
        )
        means = torch.load(out / "means.pt", weights_only=True)
        bank = torch.load(out / "full-held-out-rlens-n16.pt", weights_only=True)
        corrections = quadratic(bank, cache, means, "full")
        methods["H_K32_fixed"] = CachedCorrection(
            baselines[32], cache.residuals_L_dict_PN, corrections, 0.25
        )
    ranks = ReadoutEvalRunner(
        model, methods, layers=layers, max_seq_len=512, excluded_token_ids=ex
    ).run(held)
    ranks.to_csv(dest / "held-out-ranks.csv.gz", index=False)
    keys = ["eval", "item", "intermediate", "layer"]
    earlier = pd.read_csv(
        root / "results/E1" / tag / "held-out-ranks.csv.gz", keep_default_na=False
    )
    old = earlier[earlier.lens == "Jpp"].set_index(keys)["rank"].sort_index()
    new = ranks[ranks.lens == "Jpp"].set_index(keys)["rank"].sort_index()
    if not old.index.equals(new.index):
        raise ValueError("earlier J++ cohort differs")
    (dest / "reference-agreement.json").write_text(
        json.dumps(
            dict(
                n_ranks=len(new),
                exact_rank_agreement=float((old == new).mean()),
                top10_agreement=float(((old <= 10) == (new <= 10)).mean()),
                gpu=torch.cuda.get_device_name(),
                torch=str(torch.__version__),
            ),
            indent=2,
        )
    )
    refs = ["Jpp", *[f"Permuted_K{k}" for k in widths]]
    if 32 in widths:
        refs.append("Jpp_K32")
    summary = summarize(ranks, references=refs)
    summary.to_csv(dest / "summary.csv", index=False)
    adj = summarize(
        ranks,
        references=[x for x in refs if not x.startswith("Permuted")],
        confidence=0.99,
    )
    adj.to_csv(dest / "exploratory-adjusted.csv", index=False)
    (dest / "result.json").write_text(
        json.dumps(
            dict(
                model=args.model,
                item_split_seed=0,
                router_seed=0,
                widths=widths,
                fit_items=len(fit),
                held_out_items=len(held),
                selected=selected,
                positions_per_layer=len(positions),
                wiki_text_ids=list(range(16)),
                smoothing_count=16,
                method="preserve signed J++ weights, scale by inverse smoothed cluster curvature, renormalize L2",
                classification="exploratory after earlier cohort results; author-published K32 is positive control",
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
