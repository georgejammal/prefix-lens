"""Record all eight original BF16-benchmark expert recalls, including unobserved pilot clusters."""

import json
from pathlib import Path
import pandas as pd
import torch
import jpp_cli as cli
from workspace_lens import get_hf_model
from workspace_lens.fitting.condense_experts.expert_jacobians import ExpertJacobians
from workspace_lens.fitting.condense_experts.fitter import ExpertWeightingFitter
from hlens.cache import readout_cache

root = Path("..").resolve()
model_name = "Qwen/Qwen3-1.7B-Base"
tag = model_name.split("/")[-1]
out = root / "artifacts" / tag
dest = root / "results/P5" / tag / "expert-reference.csv"
if dest.exists():
    raise SystemExit(0)
model = get_hf_model(model_name, attn_implementation="sdpa")
model._hf_model.eval().requires_grad_(False)
layers = sorted(torch.load(out / "means.pt", weights_only=True))
xs, fit, excluded = cli.load_items_and_exclusions(
    model,
    eval_data_dir="data/jlens/evaluations",
    correctness_csv=str(root / "results/R1" / tag / "correctness.csv"),
    hf_model_name=model_name,
    layers=layers,
    readout_max_seq_len=512,
    items_spec="fit:0",
)
cache = readout_cache(
    cli.readout_runner(model, layers=layers, max_seq_len=512),
    xs,
    out / "all-residuals.pt",
    model_name,
)
experts = ExpertJacobians.load(str(out / "rlens_experts.pt"))
fitter = ExpertWeightingFitter(model, experts, cache, excluded_token_ids=excluded)
pairs, subset = fitter.fitting_pairs([x.name for x in fit])
rows = []
with torch.no_grad():
    for layer in layers:
        logits, scores = fitter._layer_logits_and_single_expert_scores(
            layer, pairs, subset, pass_k=10
        )
        assert len(scores) == 8
        rows.extend(
            dict(layer=layer, cluster=k, expert_recall=float(value))
            for k, value in enumerate(scores)
        )
        del logits
df = pd.DataFrame(rows)
tmp = dest.with_suffix(".partial")
df.to_csv(tmp, index=False)
tmp.replace(dest)
