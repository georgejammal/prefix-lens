"""Refit a published larger-expert J++ comparator on the exact primary task and text inputs."""

import fcntl, json, subprocess, sys, time
from pathlib import Path
import torch
import jpp_cli as cli
from h_prepare import checkout_revision
from workspace_lens import get_hf_model

root = Path("..").resolve()
model_name = "Qwen/Qwen3-1.7B"
tag = model_name.split("/")[-1]
dest = root / "results/expert-count" / tag
dest.mkdir(parents=True, exist_ok=True)
guard = (dest / "wide-fit.lock").open("a")
fcntl.flock(guard.fileno(), fcntl.LOCK_EX)
if (dest / "fit-completed.json").exists():
    raise SystemExit(0)
isolated = root / "artifacts/K32-study"
out = isolated / "artifacts" / tag
out.mkdir(parents=True, exist_ok=True)
(isolated / "results/R1").mkdir(parents=True, exist_ok=True)
for path, src in [
    (isolated / "results/R1" / tag, root / "results/R1" / tag),
    (isolated / "artifacts/prompts.json", root / "artifacts/prompts.json"),
    (out / "all-residuals.pt", root / "artifacts" / tag / "all-residuals.pt"),
]:
    if not path.exists():
        path.symlink_to(src, target_is_directory=src.is_dir())
if not (out / "router.pt").exists():
    model = get_hf_model(model_name, attn_implementation="sdpa")
    model._hf_model.eval().requires_grad_(False)
    torch.manual_seed(0)
    prompts = json.loads((root / "artifacts/prompts.json").read_text())
    layers = [i * model.n_layers // 8 for i in range(1, 8)]
    router = cli.fit_router(
        model,
        prompts,
        layers=layers,
        num_clusters=32,
        projection_dim=64,
        skip_first_n_positions=16,
        max_seq_len=128,
        seed=0,
    )
    router.save(str(out / "router.pt"))
    del model, router
    torch.cuda.empty_cache()
for stage in ["fit", "weight"]:
    measured = isolated / "results/R4" / tag / "rlens" / stage / "result.json"
    if not measured.exists():
        subprocess.run(
            [
                sys.executable,
                "scripts/h_fit.py",
                stage,
                model_name,
                "rlens",
                "--root",
                str(isolated),
                "--rows",
                "16",
                "--prompts",
                "64",
                "--experts",
                "32",
            ],
            check=True,
        )
    (dest / (stage + "-metadata.json")).write_bytes(measured.read_bytes())
(dest / "signed-weights.json").write_bytes((out / "Jpp_weights.json").read_bytes())
(dest / "fit-completed.json").write_text(
    json.dumps(
        dict(
            model=model_name,
            seed=0,
            experts=32,
            router_texts=1000,
            jacobian_texts=64,
            git=checkout_revision(),
        ),
        indent=2,
    )
)
