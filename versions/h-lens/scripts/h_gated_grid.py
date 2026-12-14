"""Expand the exploratory grid only after a prespecified dense-model pilot passes."""

import argparse
import fcntl
import hashlib
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import jpp_cli as cli
from h_bootstrap import summarize
from h_full import compute_batch
from h_score import CachedCorrection, quadratic
from hlens.cache import readout_cache
from hlens.graph import TransportGraph
from hlens.tuned import cache_positions
from hlens.readouts import CenteredReadout
from lens_evals.readout_evals.readout_evals import ReadoutEvalRunner
from lens_evals.readout_evals.readout_eval_scoring import pass_at_k_over_layers
from workspace_lens import get_hf_model
from workspace_lens.fitting.condense_experts.expert_jacobians import ExpertJacobians


def passing_gates(results):
    passing = []
    for model in ("Qwen3-1.7B", "Qwen3-1.7B-Base"):
        for phase, flag in [
            ("P1", "gate_A_i"),
            ("P3", "gate_A_ii"),
            ("P5", "gate_A_iii"),
        ]:
            for fname in ("result.json", "extended-result.json"):
                file = results / phase / model / fname
                if not file.exists():
                    continue
                evidence = json.loads(file.read_text())
                if (
                    phase == "P3"
                    and fname == "result.json"
                    and evidence.get("args", {}).get("extended")
                ):
                    continue
                if evidence.get(flag):
                    passing.append(str(file.relative_to(results)))
    return passing


class MeanResidualReadout:
    def __init__(self, anchor, mean, coefficient):
        self.anchor, self.mean, self.coefficient = anchor, mean, coefficient
        self.source_layers = anchor.source_layers

    def move_parameters_to_device(self, device):
        self.anchor.move_parameters_to_device(device)
        self.mean = self.mean.to(device)

    def transport(self, h, layer):
        return self.anchor.transport(h, layer) + self.coefficient * self.mean.to(h)


def random_terms(model, cache, means, cal_input):
    doc, s = cal_input
    model._hf_model.set_attn_implementation("eager")
    model._hf_model.float()
    torch.backends.cuda.matmul.allow_tf32 = False
    items = cache.item_keys
    terms = {}
    for l in cache.layers:
        norms = (cache.residuals_L_dict_PN[l] - means[l]).norm(dim=-1)
        random = []
        for (task, key), length in zip(items, norms, strict=True):
            seed = int.from_bytes(
                hashlib.sha256(f"random-control-v1|{task}|{key}|{l}".encode()).digest()[
                    :8
                ],
                "little",
            )
            r = torch.randn(
                model.d_model, generator=torch.Generator().manual_seed(seed)
            )
            random.append(r / r.norm() * length)
        graph = TransportGraph(model, doc, l)
        f = graph.derivatives(s, "rlens")
        terms[l] = (
            torch.cat(
                [
                    compute_batch(
                        f, graph.base[0, s], chunk.to(model.input_device), "rlens"
                    ).cpu()
                    for chunk in torch.stack(random).split(8)
                ]
            )
            * 0.5
        )
    return terms


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    args = parser.parse_args()
    root = Path("..").resolve()
    results = root / "results"
    tag = args.model.split("/")[-1]
    out = root / "artifacts" / tag
    passed = passing_gates(results)
    if not passed:
        raise SystemExit("A positive pilot gate has not been measured")
    tgt = results / "E1" / tag / "extended"
    tgt.mkdir(exist_ok=True, parents=True)
    guard = (out / "extended-grid.lock").open("a")
    fcntl.flock(guard.fileno(), fcntl.LOCK_EX)
    if (tgt / "result.json").exists():
        return
    n = 4
    for split in ("fit", "held-out"):
        for mode in ("none", "rebuilt"):
            if not (out / f"full-{split}-{mode}-n{n}.pt").exists():
                subprocess.run(
                    [
                        sys.executable,
                        "scripts/h_full.py",
                        args.model,
                        split,
                        "--mode",
                        mode,
                        "--calibration",
                        str(n),
                        "--chunk",
                        "8",
                    ],
                    check=True,
                )
    model = get_hf_model(args.model, attn_implementation="sdpa")
    model._hf_model.eval().requires_grad_(False)
    curvature_model = get_hf_model(args.model, attn_implementation="eager")
    curvature_model._hf_model.float().eval().requires_grad_(False)
    means = torch.load(out / "means.pt", weights_only=True)
    layers = sorted(means)
    regular = cli.load_lenses(
        [str(out / "Jpp.pt")], model, hf_model_name=args.model, layers=layers
    )["Jpp"]
    centered = CenteredReadout(regular, means)
    experts = ExpertJacobians.load(str(out / "rlens_experts.pt"))
    survey = pd.read_csv(results / "P5" / tag / "experts.csv")
    opts = {}
    for source in ("kappa", "remainder"):
        for lam in (0, 0.25, 1, 4, 16):
            weights = {}
            for layer in layers:
                block = (
                    survey[survey.layer == layer]
                    .set_index("cluster")[source]
                    .reindex(range(experts.num_experts))
                )
                x = block.fillna(block.median()).to_numpy()
                w = torch.as_tensor(
                    1 / (1 + lam * x / max(np.median(x), 1e-20)), dtype=torch.float32
                )
                weights[layer] = w / w.sum()
            opts[f"{source}_{lam}"] = experts.combine(
                weights, checkpoint_name=f"{source}_{lam}"
            )
    del experts
    chosen_path = tgt / "weights-locked.json"
    probes = {}
    texts = json.loads((root / "artifacts/prompts.json").read_text())
    bank, _ = cache_positions(model, texts[:64], [])
    mean_final = bank[model.n_layers - 1].float().mean(0)
    del bank
    for gamma in (0, 0.25, 0.5, 1):
        opts[f"mean_{gamma}"] = MeanResidualReadout(centered, mean_final, gamma)
    for split in ("fit", "held-out"):
        _, items, excluded = cli.load_items_and_exclusions(
            model,
            eval_data_dir="data/jlens/evaluations",
            correctness_csv=str(results / "R1" / tag / "correctness.csv"),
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
        if split == "fit" and not chosen_path.exists():
            rr = ReadoutEvalRunner(
                model, opts, layers=layers, max_seq_len=512, excluded_token_ids=excluded
            ).run(items)
            rr.to_csv(tgt / "expert-fit-ranks.csv.gz", index=False)
            fit_table = pass_at_k_over_layers(rr, [1, 10])
            fit_table.to_csv(tgt / "expert-fit-scores.csv", index=False)
            scores = (
                fit_table.query('eval=="macro" and k==10').set_index("lens").pass_at_k
            )
            settings = {
                s: min(
                    [k for k in opts if k.startswith(s + "_")],
                    key=lambda k: (-scores[k], float(k.split("_")[1])),
                )
                for s in ("kappa", "remainder", "mean")
            }
            with chosen_path.open("x") as f:
                json.dump(settings, f, indent=2)
        settings = json.loads(chosen_path.read_text())
        methods = {
            "Jpp": regular,
            "Jpp_centered": centered,
            "L4": opts[settings["kappa"]],
            "L4r": opts[settings["remainder"]],
            "L3b": opts[settings["mean"]],
        }
        for mode, key in [
            ("rlens", "L5_frozen_N4"),
            ("none", "L5n_true_N4"),
            ("rebuilt", "L5f_rebuilt_N4"),
        ]:
            bank = torch.load(out / f"full-{split}-{mode}-n{n}.pt", weights_only=True)
            values = quadratic(bank, cache, means, "full")
            methods[key] = CachedCorrection(
                centered, cache.residuals_L_dict_PN, values, 1.0
            )
            if mode == "rlens":
                methods["L7"] = CachedCorrection(
                    CenteredReadout(methods["L4"], means),
                    cache.residuals_L_dict_PN,
                    values,
                    1.0,
                )
                doc, s = bank["points"][0]
                generic = random_terms(
                    curvature_model,
                    cache,
                    means,
                    (curvature_model.encode(texts[doc], max_length=128), s),
                )
                methods["L6r"] = CachedCorrection(
                    centered, cache.residuals_L_dict_PN, generic, 1.0
                )
        ranks = ReadoutEvalRunner(
            model, methods, layers=layers, max_seq_len=512, excluded_token_ids=excluded
        ).run(items)
        ranks.to_csv(tgt / (split + "-ranks.csv.gz"), index=False)
        if split == "held-out":
            summarize(
                ranks, references=["Jpp", "Jpp_centered", "L5_frozen_N4", "L6r"]
            ).to_csv(tgt / "summary.csv", index=False)
    (tgt / "result.json").write_text(
        json.dumps(
            dict(
                model=args.model,
                n_calibration=n,
                passing_gates=passed,
                frozen_coefficient=1,
                anchor="centred",
                selected_expert_settings=settings,
                claims="exploratory only",
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
