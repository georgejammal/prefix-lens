"""Benchmark and fit upstream expert Jacobians with resumable per-model checkpoints."""

import argparse
import gc
import json
import logging
import time
from pathlib import Path

import torch
import jpp_cli as cli
from h_prepare import metadata
from workspace_lens import get_hf_model
from workspace_lens.config import LensConfig
from workspace_lens.fitting.expert_fitting import ExpertJacobianTrainer
from workspace_lens.fitting.relp_fitting import ExpertJacobianRelPTrainer
from workspace_lens.routing.router import ActivationRouterCollection


# Fit the initial J++ reproduction and compare linear, tuned and quadratic readouts. The
# local hlens package contains the derivative operators and precision guards.


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["time", "fit", "weight"])
    p.add_argument("model")
    p.add_argument("mode", choices=["rlens", "none"])
    p.add_argument("--rows", type=int, nargs="+", default=[16, 64, 128])
    p.add_argument("--experts", type=int, default=8)
    p.add_argument("--prompts", type=int, default=64)
    p.add_argument("--root", default="..")
    args = p.parse_args()
    start = time.monotonic()
    logging.basicConfig(level=logging.INFO)
    torch.manual_seed(0)
    root, name = Path(args.root).resolve(), args.model.split("/")[-1]
    out = root / "artifacts" / name
    dest = (
        root
        / "results"
        / ("R3" if args.stage == "time" else "R4")
        / name
        / args.mode
        / args.stage
    )
    dest.mkdir(parents=True, exist_ok=True)
    prompts = json.loads((root / "artifacts/prompts.json").read_bytes())[: args.prompts]
    model = get_hf_model(args.model, attn_implementation="sdpa")
    model._hf_model.eval().requires_grad_(False)
    layers = [i * model.n_layers // 8 for i in range(1, 8)]
    router = ActivationRouterCollection.load(str(out / "router.pt"))
    trainer_type = (
        ExpertJacobianTrainer if args.mode == "none" else ExpertJacobianRelPTrainer
    )

    def trainer(rows):
        conf = LensConfig(
            hf_model_name=args.model,
            source_layers=layers,
            relative_end_transport_layer=-1,
            jacobian_rows_per_pass=rows,
            max_seq_len=128,
            skip_first_n_positions=16,
            checkpoint_every_n_prompts=4,
            checkpoint_name=args.mode,
            artifacts_base_dir=str(out),
            lrp_mode=args.mode,
        )
        return trainer_type(
            conf, model, prompts, router_collections_K_dict={args.experts: router}
        )

    measured = {}
    if args.stage == "time":
        for rows in dict.fromkeys([*args.rows, 8, 4, 2, 1]):
            if rows not in args.rows and any(not v["oom"] for v in measured.values()):
                break
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            current = trainer(rows)
            times = []
            try:
                for i in range(2):
                    torch.cuda.synchronize()
                    before = time.monotonic()
                    current.fit_step(prompts[i], prompt_idx=i)
                    torch.cuda.synchronize()
                    times.append(time.monotonic() - before)
            except torch.OutOfMemoryError:
                pass
            measured[str(rows)] = {
                "seconds": times,
                "oom": len(times) < 2,
                "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
            }
            del current
            gc.collect()
            (dest / "result.json").write_text(
                json.dumps(
                    {**metadata(args.model, model, start, args), "timings": measured},
                    indent=2,
                )
            )
        return

    if args.stage == "fit":
        current = trainer(args.rows[0])
        directory = Path(current.config.checkpoint_path)
        if (directory / f"experts_K{args.experts}_checkpoint.pt").exists():
            current = trainer_type.from_checkpoint_dir(
                str(directory),
                prompts,
                router_collections_K_dict={args.experts: router},
                model=model,
            )
        current.fit()
        count = current.completed_prompt_count
        assert count == len(prompts), (count, len(prompts))
        del current
        gc.collect()
        experts = cli.merge_experts(
            [str(directory)],
            num_clusters=args.experts,
            checkpoint_name=args.mode,
            device="cpu",
        )
        experts.save(str(out / (args.mode + "_experts.pt")))
        pooled = experts.pooled_lens(checkpoint_name="pooled_" + args.mode)
        pooled.save(
            str(out / ("R.pt" if args.mode == "rlens" else "J.pt")), dtype=torch.float32
        )
        measured = {"completed_prompts": count, "directory": str(directory)}
    else:
        from workspace_lens.fitting.condense_experts.expert_jacobians import (
            ExpertJacobians,
        )

        experts = ExpertJacobians.load(str(out / (args.mode + "_experts.pt")))
        all_items, selected, excluded = cli.load_items_and_exclusions(
            model,
            eval_data_dir="data/jlens/evaluations",
            correctness_csv=str(root / "results/R1" / name / "correctness.csv"),
            hf_model_name=args.model,
            layers=layers,
            readout_max_seq_len=512,
            items_spec="fit:0",
            fit_fraction=0.2,
        )
        w, lens = cli.fit_weights(
            model,
            experts,
            all_items,
            layers=layers,
            excluded_token_ids=excluded,
            cache_path=str(out / "all-residuals.pt"),
            checkpoint_name="fitted_" + args.mode,
            hf_model_name=args.model,
            fitting_item_names=[x.name for x in selected],
        )
        lens_name = "Jpp" if args.mode == "rlens" else "Jpp_noLRP"
        lens.save(str(out / (lens_name + ".pt")), dtype=torch.float32)
        w.save(str(out / (lens_name + "_weights.json")))
        measured = {"fit_keys": [[x.eval_slug, x.name] for x in selected]}
    (dest / "result.json").write_text(
        json.dumps({**metadata(args.model, model, start, args), **measured}, indent=2)
        + "\n"
    )


if __name__ == "__main__":
    main()
