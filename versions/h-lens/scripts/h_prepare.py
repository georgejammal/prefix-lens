"""Grade, split, and prepare the matching affine baseline or upstream J++ router."""

import argparse
import hashlib
import importlib.util
import json
import os
import subprocess
import time
from pathlib import Path

import pandas as pd
import torch
import jpp_cli as cli
from hlens.tuned import fit_tuned
from lens_evals.readout_evals.readout_eval_items import (
    filter_items_by_correctness,
    load_readout_eval_items,
    MACRO_EVALS,
    split_fitting_items,
)
from workspace_lens import get_hf_model


def pinned_revision(model_name, model):
    from huggingface_hub.constants import HF_HUB_CACHE

    repo = Path(HF_HUB_CACHE) / ("models--" + model_name.replace("/", "--"))
    path = repo / "snapshots" / (repo / "refs" / "main").read_text().strip()
    if len(path.name) != 40 or not (path / "config.json").is_file():
        raise ValueError("pinned offline snapshot missing")

    reported = model._hf_model.config._commit_hash
    if reported is not None and reported != path.name:
        raise ValueError("loaded config and offline snapshot disagree")
    return path.name


def checkout_revision():
    # The cluster compute images may not include the git executable.
    git = Path(__file__).resolve().parents[1] / ".git"
    if git.is_dir():
        head = (git / "HEAD").read_text().strip()
        if head.startswith("ref: "):
            ref = head[5:]
            if (git / ref).exists():
                head = (git / ref).read_text().strip()
            else:
                packed = (git / "packed-refs").read_text().splitlines()
                head = next(row.split()[0] for row in packed if row.endswith(" " + ref))
        if len(head) == 40 and all(c in "0123456789abcdef" for c in head):
            return head
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1], text=True
    ).strip()


def metadata(model_name, model, start, args):
    return {
        "args": vars(args),
        "model": model_name,
        "model_revision": pinned_revision(model_name, model),
        "git": checkout_revision(),
        "torch": str(torch.__version__),
        "dtype": str(next(model._hf_model.parameters()).dtype),
        "seed": 0,
        "wall_seconds": time.monotonic() - start,
        "gpu": torch.cuda.get_device_name(),
        "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["grade", "router", "tuned"])
    p.add_argument("model")
    p.add_argument("--root", default="..")
    args = p.parse_args()
    start = time.monotonic()
    assert importlib.util.find_spec("fla") is None
    torch.manual_seed(0)
    root = Path(args.root).resolve()
    model = get_hf_model(args.model, attn_implementation="sdpa")
    model._hf_model.eval().requires_grad_(False)
    layers = [i * model.n_layers // 8 for i in range(1, 8)]
    name = args.model.split("/")[-1]
    out = root / "artifacts" / name
    out.mkdir(parents=True, exist_ok=True)
    results = (
        root
        / "results"
        / {"grade": "R1", "router": "R4", "tuned": "T1"}[args.stage]
        / name
    )
    results.mkdir(parents=True, exist_ok=True)
    prompts_path = root / "artifacts/prompts.json"
    prompts = json.loads(prompts_path.read_bytes())
    extra = {
        "layers": layers,
        "prompts_sha256": hashlib.sha256(prompts_path.read_bytes()).hexdigest(),
    }
    if args.stage == "grade":
        runner = cli.readout_runner(model, layers=layers, max_seq_len=512)
        all_items = load_readout_eval_items()
        raw = load_readout_eval_items(slugs=MACRO_EVALS)
        df = runner.grade_model_correctness(all_items, hf_model_name=args.model)
        csv = results / "correctness.csv"
        df.to_csv(csv, index=False)
        kept = filter_items_by_correctness(
            raw, hf_model_name=args.model, correctness_csv=str(csv)
        )
        scoreable = runner.scoreable_items(kept)
        fit, held = split_fitting_items(scoreable, seed=0)

        def keys(xs):
            return {(x.eval_slug, x.name) for x in xs}

        assert not keys(fit) & keys(held) and keys(fit) | keys(held) == keys(scoreable)
        status = {
            key: status
            for xs, status in [
                (raw, "incorrect"),
                (kept, "unscoreable"),
                (fit, "fit"),
                (held, "held-out"),
            ]
            for key in keys(xs)
        }
        records = [
            {
                "eval": item.eval_slug,
                "item": item.name,
                "split": status[item.eval_slug, item.name],
            }
            for item in raw
        ]
        pd.DataFrame(records).to_csv(results / "split.csv", index=False)
        extra["counts"] = pd.crosstab(
            pd.DataFrame(records)["eval"], pd.DataFrame(records)["split"]
        ).to_dict()
    elif args.stage == "router":
        router = cli.fit_router(
            model,
            prompts,
            layers=layers,
            num_clusters=8,
            projection_dim=64,
            skip_first_n_positions=16,
            max_seq_len=128,
            seed=0,
        )
        router.save(str(out / "router.pt"))
    else:
        extra.update(fit_tuned(model, layers, prompts, out))
    (results / "result.json").write_text(
        json.dumps({**metadata(args.model, model, start, args), **extra}, indent=2)
        + "\n"
    )


if __name__ == "__main__":
    main()
