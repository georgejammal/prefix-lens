"""Pre-lock a nonzero diagnostic and measure the response to the curvature coefficient."""

import argparse
import fcntl
import json
from pathlib import Path

import pandas as pd
import torch
import jpp_cli as cli
from h_bootstrap import summarize
from h_score import CachedCorrection, clipped, quadratic
from hlens.cache import readout_cache
from hlens.audits import readout_audits
from hlens.readouts import CenteredReadout
from lens_evals.readout_evals.readout_evals import ReadoutEvalRunner
from lens_evals.readout_evals.readout_eval_scoring import pass_at_k_by_weighting
from workspace_lens import get_hf_model


def freeze(directory):
    path = directory / "nonzero-locked.json"
    if path.exists():
        return json.loads(path.read_text())
    scores = pd.read_csv(directory / "fit-scores.csv")
    candidates = []
    for row in scores.query('eval == "macro" and k == 10').itertuples():
        anchor, suffix = (
            ("Jpp_centered", row.lens[13:])
            if row.lens.startswith("Jpp_centered_")
            else ("Jpp", row.lens[4:])
        )
        coef, clip, scale = suffix.split("_", 2)
        coef = float(coef)
        if coef:
            candidates.append(
                (
                    (
                        -row.pass_at_k,
                        anchor != "Jpp",
                        abs(coef),
                        coef < 0,
                        scale != "raw",
                        clip != "p90",
                    ),
                    dict(
                        anchor=anchor,
                        coefficient=coef,
                        clip=clip,
                        scale=scale,
                        fit_macro=float(row.pass_at_k),
                    ),
                )
            )
    chosen = min(candidates, key=lambda x: x[0])[1]
    with path.open("x") as file:
        json.dump(chosen, file, indent=2)
    return chosen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--lock-only", action="store_true")
    args = parser.parse_args()
    root = Path("..").resolve()
    tag = args.model.split("/")[-1]
    sel = root / "results/selection" / tag
    optimum = json.loads((sel / "locked.json").read_text())
    other = freeze(sel)
    if args.lock_only:
        return
    out = root / "artifacts" / tag
    dest = root / "results/E2" / tag
    dest.mkdir(parents=True, exist_ok=True)
    guard = (out / "response-scoring.lock").open("a")
    fcntl.flock(guard.fileno(), fcntl.LOCK_EX)
    if (dest / "result.json").exists():
        return
    model = get_hf_model(args.model, attn_implementation="sdpa")
    model._hf_model.eval().requires_grad_(False)
    means = torch.load(out / "means.pt", weights_only=True)
    threshold = torch.load(out / "thresholds.pt", weights_only=True)
    layers = sorted(means)
    jpp = cli.load_lenses(
        [str(out / "Jpp.pt")], model, hf_model_name=args.model, layers=layers
    )["Jpp"]
    anchors = {"Jpp": jpp, "Jpp_centered": CenteredReadout(jpp, means)}
    for a in anchors.values():
        a.move_parameters_to_device(model.input_device)
    fit_scales = {}
    for split in ("fit", "held-out"):
        _, items, excluded = cli.load_items_and_exclusions(
            model,
            eval_data_dir="data/jlens/evaluations",
            correctness_csv=str(root / "results/R1" / tag / "correctness.csv"),
            hf_model_name=args.model,
            layers=layers,
            readout_max_seq_len=512,
            items_spec=split + ":0",
        )
        cache = readout_cache(
            cli.readout_runner(model, layers=layers, max_seq_len=512),
            items,
            out / (split + "-residuals.pt"),
            args.model,
        )
        norms = {
            l: (cache.residuals_L_dict_PN[l] - means[l]).norm(dim=1) for l in layers
        }
        methods = dict(anchors)
        for n in sorted({1, 4, optimum["n"]}):
            if n > optimum["n"]:
                continue
            bank = torch.load(out / f"full-{split}-rlens-n{n}.pt", weights_only=True)
            raw = quadratic(bank, cache, means, "full")
            if split == "fit":
                fit_scales[n] = {
                    k: {
                        l: float(
                            a.transport(
                                cache.residuals_L_dict_PN[l].to(model.input_device), l
                            )
                            .norm(dim=1)
                            .median()
                            / raw[l].norm(dim=1).median().clamp_min(1e-12)
                        )
                        for l in layers
                    }
                    for k, a in anchors.items()
                }

            def add(name, spec, shuffle=False):
                values = clipped(raw, norms, threshold, spec["clip"], shuffle)
                if spec["scale"] == "fit_norm":
                    values = {
                        l: values[l] * fit_scales[n][spec["anchor"]][l] for l in layers
                    }
                methods[name] = CachedCorrection(
                    anchors[spec["anchor"]],
                    cache.residuals_L_dict_PN,
                    values,
                    spec["coefficient"],
                )

            for coef in [-1.0, -0.5, 0.25, 0.5, 1.0, 2.0]:
                add(f"curve_n{n}_coef{coef:g}", dict(optimum, coefficient=coef))
            if n == optimum["n"]:
                for clip in ("none", "p90"):
                    for coef in (0.25, 1.0):
                        add(
                            f"trust_{clip}_coef{coef:g}",
                            dict(optimum, coefficient=coef, clip=clip),
                        )
                original = dict(
                    anchor="Jpp_centered", scale="raw", clip="none", coefficient=1.0
                )
                add("H_original", original)
                add("H_original_shuffled", original, True)
                add("H_fit_nonzero", other)
                add("H_fit_nonzero_shuffled", other, True)
        ranks = ReadoutEvalRunner(
            model, methods, layers=layers, max_seq_len=512, excluded_token_ids=excluded
        ).run(items)
        ranks.to_csv(dest / (split + "-ranks.csv.gz"), index=False)
        pass_at_k_by_weighting(ranks, [1, 10]).to_csv(
            dest / (split + "-curve.csv"), index=False
        )
        if split == "held-out":
            for method, config in [("H_original", original), ("H_fit_nonzero", other)]:
                audit_ranks = ranks[
                    ranks.lens.isin(["Jpp", "Jpp_centered", method])
                ].copy()
                audit_ranks["lens"] = audit_ranks.lens.replace({method: "H"})
                readout_audits(
                    model,
                    items,
                    cache,
                    anchors,
                    config["anchor"],
                    methods[method].corrections,
                    config["coefficient"],
                    means,
                    excluded,
                    audit_ranks,
                    dest,
                    variant=method,
                )
            keep = [
                "Jpp",
                "Jpp_centered",
                "H_original",
                "H_original_shuffled",
                "H_fit_nonzero",
                "H_fit_nonzero_shuffled",
            ]
            summary = summarize(
                ranks[ranks.lens.isin(keep)],
                references=[
                    "Jpp",
                    "Jpp_centered",
                    "H_original_shuffled",
                    "H_fit_nonzero_shuffled",
                ],
            )
            summary.to_csv(dest / "summary.csv", index=False)
    (dest / "result.json").write_text(
        json.dumps(
            dict(
                model=args.model,
                primary=optimum["coefficient"],
                strictly_nonzero=other,
                fixed_original="centred anchor, raw Taylor units, coefficient 1, no clipping",
                semantics="AD-frozen",
                exploratory=True,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
