"""Independent stock single-accelerator score and finalization of the original measured run."""

import argparse, fcntl, hashlib, json, os, platform, shutil, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
import jpp_cli as cli
from h_bootstrap import summarize
from h_prepare import checkout_revision, pinned_revision
from lens_evals.readout_evals.readout_evals import ReadoutEvalRunner
from workspace_lens import get_hf_model
from workspace_lens.utils import load_lens_file

parser = argparse.ArgumentParser()
parser.add_argument("--metadata-only", action="store_true")
parser.add_argument("--cpu", action="store_true")
args = parser.parse_args()
start = time.monotonic()
root = Path("..").resolve()
model_name = "Qwen/Qwen3.6-27B"
dest = root / "results/R7/Qwen3.6-27B"
old = pd.read_csv(dest / "held-out-ranks.csv.gz", keep_default_na=False)
table = pd.read_csv(dest / "summary.csv", keep_default_na=False)
layers = [8, 16, 24, 32, 40, 48, 56]
assert sorted(old.layer.unique().tolist()) == layers
manifest = pd.read_csv(root / "artifacts/published-model-split.csv")
assert set(old[["eval", "item"]].itertuples(index=False, name=None)) == set(
    manifest.query('split=="held-out"')[["eval", "item"]].itertuples(
        index=False, name=None
    )
)
repo_rev = "237dab6ea0e611d964bf407f13ba1655f1a6ae43"
file = Path(
    hf_hub_download(
        "koayon/jpp-lenses",
        "qwen3.6-27b/lens.pt",
        revision=repo_rev,
        local_files_only=True,
    )
)
verified = dest / "result.json"
if verified.exists() and not args.metadata_only:
    digest = json.loads(verified.read_text())["lens_sha256"]
else:
    with file.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
if file.resolve().name != digest:
    raise ValueError("released weights checksum differs")
audit = json.loads((dest / "model-sanity.json").read_text())
assert audit["gpu_count"] == 3 and audit["known_correct"] == 6
diagnostic = json.loads((dest / "tuned-audit-passed.json").read_text())
assert diagnostic["token_hashes_verified"]
adjusted = summarize(
    old[old.lens.isin(["Jpp", "Hybrid"])], references=["Jpp"], confidence=0.9875
)
adjusted.to_csv(dest / "hybrid-project-adjusted.csv", index=False)
data = dict(
    model=model_name,
    git=checkout_revision(),
    n_items=329,
    n_fit=80,
    excluded=6116,
    layers=layers,
    gpu_count=3,
    model_revision="1cda14dd71a3f47115850eb790f416f165da1cb5",
    released_lens_repo_revision=repo_rev,
    lens_sha256=digest,
    slurm_job="1346745",
    allocation_seconds=1077,
    torch=str(torch.__version__),
    dtype="torch.bfloat16",
    gpu="3 × NVIDIA GeForce RTX 3090",
    seed=0,
    host_weight_offload=False,
    metadata_recovery="Scores and raw ranks completed before git executable lookup failed. This record uses the checkout HEAD, Slurm elapsed allocation time, and a fresh hash of the released lens. Peak memory was not recorded.",
    scores=table.query(
        'eval=="macro" and k==10 and weighting=="item" and reference==""'
    ).to_dict("records"),
)
(dest / "result.json").write_text(json.dumps(data, indent=2))
if args.metadata_only:
    raise SystemExit(0)
mode = "cpu" if args.cpu else "offload"
folder = dest / ("stock-" + mode)
folder.mkdir(exist_ok=True)
guard = (folder / "run.lock").open("a")
try:
    fcntl.flock(guard.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    raise SystemExit(0)
if (folder / "result.json").exists():
    raise SystemExit(0)
if args.cpu:
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "16")))
    mapping = {"": "cpu"}
else:
    mem = torch.cuda.get_device_properties(0).total_memory / 2**30
    resident = 24 if mem > 40 else 10
    mapping = {
        "model.embed_tokens": 0,
        "model.rotary_emb": 0,
        "model.norm": 0,
        "lm_head": 0,
    }
    mapping.update(
        {f"model.layers.{l}": 0 if l < resident else "cpu" for l in range(64)}
    )
model = get_hf_model(
    model_name,
    attn_implementation="sdpa",
    device_map=mapping,
    offload_buffers=not args.cpu,
)
model._hf_model.eval().requires_grad_(False)
assert pinned_revision(model_name, model) == data["model_revision"]
_, items, ex = cli.load_items_and_exclusions(
    model,
    eval_data_dir="data/jlens/evaluations",
    correctness_csv="data/jlens/evaluations/model_correctness.csv",
    hf_model_name=model_name,
    layers=layers,
    readout_max_seq_len=512,
    items_spec="held-out:0",
)
assert len(ex) == 6116 and len(items) == 329
lens = load_lens_file(str(file), hf_model_name=model_name)
config = dict(
    lens=getattr(lens, "name", None),
    source_layers=list(lens.source_layers),
    configuration=str(getattr(lens, "config", None)),
)
# Seven published matrices fit on a single card. Use the upstream class and original .transport().
lens.jacobians_L_dict_FN = {l: lens.jacobians_L_dict_FN[l] for l in layers}
lens.source_layers = layers
runner = ReadoutEvalRunner(
    model, {"Jpp": lens}, layers=layers, max_seq_len=512, excluded_token_ids=ex
)
chunks = folder / "chunks"
chunks.mkdir(exist_ok=True)
parts = []
for i in range(0, len(items), 4):
    chunk = chunks / f"{i:04d}.csv.gz"
    if not chunk.exists():
        z = runner.run(items[i : i + 4])
        tmp = chunks / f"{i:04d}.partial.gz"
        z.to_csv(tmp, index=False)
        tmp.replace(chunk)
        print(
            "stock",
            mode,
            "scored",
            min(i + 4, len(items)),
            "of",
            len(items),
            flush=True,
        )
    z = pd.read_csv(chunk, keep_default_na=False)
    assert set(zip(z["eval"], z.item)) == {
        (x.eval_slug, x.name) for x in items[i : i + 4]
    }
    parts.append(z)
fresh = pd.concat(parts, ignore_index=True)
fresh.to_csv(folder / "held-out-ranks.csv.gz", index=False)
q = summarize(fresh, references=[])
q.to_csv(folder / "summary.csv", index=False)
idx = ["eval", "item", "intermediate", "layer"]
comp = (
    fresh.set_index(idx)["rank"]
    .sort_index()
    .to_frame("stock")
    .join(
        old[old.lens == "Jpp"].set_index(idx)["rank"].sort_index().rename("sharded"),
        how="outer",
        validate="one_to_one",
    )
)
assert not comp.isna().any().any()
counts = comp.index.droplevel("layer")
comp.to_csv(folder / "paired-ranks.csv.gz")
ci = q.query('lens=="Jpp" and weighting=="item" and k==10 and eval=="macro"').iloc[0]
info = dict(
    stock_recall10=ci.value_pp,
    items=329,
    layers=layers,
    identical_ranks=float((comp.stock == comp.sharded).mean()),
    matching_top10=float(((comp.stock <= 10) == (comp.sharded <= 10)).mean()),
    n_ranks=len(comp),
    seconds=time.monotonic() - start,
    backend="all-CPU stock model"
    if args.cpu
    else "single GPU with host-offloaded transformer blocks",
    stock_runner="upstream JacobianLens and ReadoutEvalRunner",
    host=platform.node(),
    slurm_job=os.environ.get("SLURM_JOB_ID"),
    released_checkpoint=config,
)
(folder / "result.json").write_text(json.dumps(info, indent=2))

canonical = dest / "independent"
canonical.mkdir(exist_ok=True)
with (canonical / "publish.lock").open("a") as lock:
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
    if not (canonical / "result.json").exists():
        for filename in [
            "summary.csv",
            "paired-ranks.csv.gz",
            "held-out-ranks.csv.gz",
            "result.json",
        ]:
            shutil.copy2(folder / filename, canonical / filename)
