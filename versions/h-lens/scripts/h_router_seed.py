"""Replicate the upstream 64-prompt IT fit with a second independently fitted router."""

import fcntl
import json
import subprocess
import sys
import time
from pathlib import Path
import torch
import jpp_cli as cli
from h_bootstrap import summarize
from h_prepare import metadata
from lens_evals.readout_evals.readout_evals import ReadoutEvalRunner
from workspace_lens import get_hf_model
from workspace_lens.utils import load_lens_file


def main():
    start = time.monotonic()
    root = Path("..").resolve()
    name = "Qwen/Qwen3-1.7B"
    tag = name.split("/")[-1]
    dest = root / "results/R4" / tag / "router-seed-1"
    dest.mkdir(exist_ok=True, parents=True)
    guard = (dest / "run.lock").open("a")
    fcntl.flock(guard.fileno(), fcntl.LOCK_EX)
    if (dest / "result.json").exists():
        return
    isolated = root / "artifacts/seed1-study"
    out = isolated / "artifacts" / tag
    out.mkdir(exist_ok=True, parents=True)
    (isolated / "results/R1").mkdir(exist_ok=True, parents=True)
    for target, source in [
        (isolated / "artifacts/prompts.json", root / "artifacts/prompts.json"),
        (isolated / "results/R1" / tag, root / "results/R1" / tag),
    ]:
        if not target.exists():
            target.symlink_to(source, target_is_directory=source.is_dir())
    prompts = json.loads((root / "artifacts/prompts.json").read_text())
    if not (out / "router.pt").exists():
        model = get_hf_model(name, attn_implementation="sdpa")
        model._hf_model.eval().requires_grad_(False)
        layers = [i * model.n_layers // 8 for i in range(1, 8)]
        router = cli.fit_router(
            model,
            prompts,
            layers=layers,
            num_clusters=8,
            projection_dim=64,
            skip_first_n_positions=16,
            max_seq_len=128,
            seed=1,
        )
        router.save(str(out / "router.pt"))
        del model, router
        torch.cuda.empty_cache()
    for stage in ("fit", "weight"):
        target = isolated / "results/R4" / tag / "rlens" / stage / "result.json"
        if not target.exists():
            subprocess.run(
                [
                    sys.executable,
                    "scripts/h_fit.py",
                    stage,
                    name,
                    "rlens",
                    "--root",
                    str(isolated),
                    "--prompts",
                    "64",
                    "--rows",
                    "16",
                ],
                check=True,
            )
        (dest / (stage + "-result.json")).write_bytes(target.read_bytes())
    model = get_hf_model(name, attn_implementation="sdpa")
    model._hf_model.eval().requires_grad_(False)
    layers = [i * model.n_layers // 8 for i in range(1, 8)]
    _, items, excluded = cli.load_items_and_exclusions(
        model,
        eval_data_dir="data/jlens/evaluations",
        correctness_csv=str(root / "results/R1" / tag / "correctness.csv"),
        hf_model_name=name,
        layers=layers,
        readout_max_seq_len=512,
        items_spec="held-out:0",
    )
    methods = {
        "Jpp": load_lens_file(
            str(root / "artifacts" / tag / "Jpp.pt"), hf_model_name=name
        ),
        "Jpp_seed1": load_lens_file(str(out / "Jpp.pt"), hf_model_name=name),
    }
    ranks = ReadoutEvalRunner(
        model, methods, layers=layers, max_seq_len=512, excluded_token_ids=excluded
    ).run(items)
    ranks.to_csv(dest / "held-out-ranks.csv.gz", index=False)
    summarize(ranks, references=["Jpp"]).to_csv(dest / "summary.csv", index=False)
    (dest / "result.json").write_text(
        json.dumps(
            dict(
                model=name,
                split_seed=0,
                router_seed=1,
                n_fit_prompts=64,
                held_out_items=len(items),
                wall_seconds=time.monotonic() - start,
                comparison="original J++ vs independently routed J++, same labelled fit items",
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
