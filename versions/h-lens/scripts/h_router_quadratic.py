"""Learn the residual dependence of upstream expert Jacobians from unlabelled WikiText."""

import fcntl
import argparse
import hashlib
import json
import time
from pathlib import Path

import pandas as pd
import torch
import jpp_cli as cli
from h_bootstrap import summarize
from h_prepare import metadata
from h_score import CachedCorrection, clipped, fit_scores
from hlens.cache import readout_cache
from hlens.tuned import cache_positions, load_tuned
from lens_evals.readout_evals.readout_evals import ReadoutEvalRunner
from workspace_lens import get_hf_model
from workspace_lens.fitting.condense_experts.expert_jacobians import ExpertJacobians
from workspace_lens.routing.router import ActivationRouterCollection


def learn_gate(x, assignments, basis, num_experts):
    projected = x @ basis
    scale = projected.std(0, unbiased=False).clamp_min(1e-7)
    z = projected / scale
    labels = torch.nn.functional.one_hot(assignments, num_classes=num_experts).float()
    targets = labels - labels.mean(0)
    gram = z.T @ z
    ridge = 0.1 * gram.diag().mean().clamp_min(1e-8)
    B = torch.linalg.solve(
        gram + ridge * torch.eye(gram.shape[0], device=x.device), z.T @ targets
    )
    return (basis / scale) @ B


def corrections(cache, means, gate, experts, device):
    result = {}
    for l in cache.layers:
        delta = (cache.residuals_L_dict_PN[l] - means[l]).to(device)
        g = delta @ gate[l].to(device)
        mats = experts.experts_L_dict_EFN[l].to(device=device, dtype=torch.float32)
        individual = torch.einsum("pn,efn->pef", delta, mats)
        result[l] = (0.5 * (g[:, :, None] * individual).sum(1)).cpu()
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["select", "test"])
    a = p.parse_args()
    name = "Qwen/Qwen3-1.7B-Base"
    t0 = time.monotonic()
    root = Path("..").resolve()
    tag = name.split("/")[-1]
    out = root / "artifacts" / tag
    dest = root / "results/router-quadratic" / tag
    dest.mkdir(exist_ok=True, parents=True)
    lockpath = dest / "locked.json"
    guard = (out / ("router-quadratic-" + a.stage + ".lock")).open("a")
    fcntl.flock(guard.fileno(), fcntl.LOCK_EX)
    if a.stage == "test" and (dest / "result.json").exists():
        return
    if a.stage == "select" and lockpath.exists():
        return
    if a.stage == "test" and not lockpath.exists():
        raise RuntimeError("missing prospective Base candidate lock")
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = get_hf_model(name, attn_implementation="sdpa")
    model._hf_model.eval().requires_grad_(False)
    means = torch.load(out / "means.pt", weights_only=True)
    layers = sorted(means)
    router = ActivationRouterCollection.load(str(out / "router.pt"))
    experts = ExpertJacobians.load(str(out / "rlens_experts.pt"))
    jac = cli.load_lenses(
        [str(out / "Jpp.pt")], model, hf_model_name=name, layers=layers
    )["Jpp"]
    thresholds = torch.load(out / "thresholds.pt", weights_only=True)
    split = "fit" if a.stage == "select" else "held-out"
    _, items, excluded = cli.load_items_and_exclusions(
        model,
        eval_data_dir="data/jlens/evaluations",
        correctness_csv=str(root / "results/R1" / tag / "correctness.csv"),
        hf_model_name=name,
        layers=layers,
        readout_max_seq_len=512,
        items_spec=split + ":0",
    )
    cache = readout_cache(
        cli.readout_runner(model, layers=layers, max_seq_len=512),
        items,
        out / (split + "-residuals.pt"),
        name,
    )
    gate_file = out / "conditional-expert-ridge.pt"
    if a.stage == "select":
        texts = json.loads((root / "artifacts/prompts.json").read_text())
        train, identities = cache_positions(model, texts[:64], layers)
        gate = {}
        for l in layers:
            h = train[l].float().to(model.input_device)
            mu = means[l].to(h)
            if not torch.allclose(h.mean(0), mu, atol=2e-4, rtol=2e-4):
                raise ValueError("changed WikiText reference mean")
            basis = router.layer_routers_L_dict[l].pca_components_ND.to(h)
            idx = router.assign(h, l)
            gate[l] = learn_gate(h - mu, idx, basis, experts.num_experts).cpu()
        torch.save(gate, gate_file)
    else:
        gate = torch.load(gate_file, weights_only=True)
    raw = corrections(cache, means, gate, experts, model.input_device)
    norms = {l: (cache.residuals_L_dict_PN[l] - means[l]).norm(dim=1) for l in layers}
    if a.stage == "select":
        best, df, table, scales = fit_scores(
            model, {"Jpp": jac}, cache, raw, norms, thresholds, excluded
        )
        df.to_csv(dest / "fit-ranks.csv.gz", index=False)
        table.to_csv(dest / "fit-scores.csv", index=False)
        with lockpath.open("x") as file:
            json.dump(
                dict(
                    **best,
                    model=name,
                    layer_scales=scales["Jpp"],
                    fit_keys=cache.item_keys,
                    training_positions=sum(x["kept"] for x in identities),
                    fit_scores_sha256=hashlib.sha256(
                        (dest / "fit-scores.csv").read_bytes()
                    ).hexdigest(),
                    gate_sha256=hashlib.sha256(gate_file.read_bytes()).hexdigest(),
                    stage=metadata(name, model, t0, a),
                ),
                file,
                indent=2,
            )
        return
    cfg = json.loads(lockpath.read_text())
    if cfg["gate_sha256"] != hashlib.sha256(gate_file.read_bytes()).hexdigest() or set(
        cache.item_keys
    ) & set(map(tuple, cfg["fit_keys"])):
        raise ValueError("changed gate fit or split overlap")
    methods = cli.load_lenses(["logit"], model, hf_model_name=name, layers=layers)
    methods.update(Jpp=jac, Tuned=load_tuned(out / "tuned.pt", model.input_device))
    for label, shuffle in [("Router_H", False), ("Router_H_shuffled", True)]:
        values = clipped(raw, norms, thresholds, cfg["clip"], shuffle)
        if cfg["scale"] == "fit_norm":
            values = {l: x * cfg["layer_scales"][str(l)] for l, x in values.items()}
        methods[label] = CachedCorrection(
            jac, cache.residuals_L_dict_PN, values, cfg["coefficient"]
        )
    ranks = ReadoutEvalRunner(
        model, methods, layers=layers, max_seq_len=512, excluded_token_ids=excluded
    ).run(items)
    ranks.to_csv(dest / "held-out-ranks.csv.gz", index=False)
    summarize(ranks, references=["Jpp", "Router_H_shuffled", "logit", "Tuned"]).to_csv(
        dest / "summary.csv", index=False
    )
    summarize(
        ranks[ranks.lens.isin(["Jpp", "Router_H"])],
        references=["Jpp"],
        confidence=0.9875,
    ).to_csv(dest / "project-adjusted.csv", index=False)
    (dest / "result.json").write_text(
        json.dumps(
            dict(
                **metadata(name, model, t0, a),
                held_out=len(items),
                candidate=cfg["coefficient"],
                meaning="quadratic learned from conditional original expert Jacobians; distinct from the transformer Hessian",
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
