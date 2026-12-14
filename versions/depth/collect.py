"""Collect benchmark and calibration residuals from the pinned paper checkpoint."""

import json
from pathlib import Path

import pandas as pd
import torch
from huggingface_hub.constants import HF_HUB_CACHE
from safetensors import safe_open

import jpp_cli as cli
from h_prepare import pinned_revision
from hlens.device import staged_dispatch
from hlens.tuned import cache_positions
from lens_evals.readout_evals.readout_evals import ReadoutEvalRunner
from workspace_lens import get_hf_model

ROOT = Path("..").resolve()
BANK = ROOT / "artifacts/depth-grid"
MODEL = "Qwen/Qwen3.6-27B"
REV = "1cda14dd71a3f47115850eb790f416f165da1cb5"
LAYERS = list(range(63))


def collect():
    BANK.mkdir(parents=True, exist_ok=True)
    model = get_hf_model(
        MODEL,
        revision=REV,
        attn_implementation="sdpa",
        device_map="auto",
        max_memory={0: "30GiB", 1: "33GiB", "cpu": "20GiB"},
    )
    model._hf_model.eval().requires_grad_(False)
    assert pinned_revision(MODEL, model) == REV
    assert all(
        str(v) not in {"cpu", "disk"} for v in model._hf_model.hf_device_map.values()
    )
    snap = Path(HF_HUB_CACHE) / "models--Qwen--Qwen3.6-27B/snapshots" / REV
    weights = json.loads((snap / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    for l in [0, 16, 31, 32, 47, 63]:
        key = next(k for k in weights if k.endswith(f"layers.{l}.mlp.down_proj.weight"))
        with safe_open(snap / weights[key], framework="pt", device="cpu") as f:
            assert torch.equal(
                f.get_slice(key)[:4, :16],
                model.layers[l].mlp.down_proj.weight[:4, :16].cpu(),
            )
    _, items, excluded = cli.load_items_and_exclusions(
        model,
        eval_data_dir="data/jlens/evaluations",
        correctness_csv="data/jlens/evaluations/model_correctness.csv",
        hf_model_name=MODEL,
        layers=LAYERS,
        readout_max_seq_len=512,
        items_spec="held-out:0",
    )
    expected = pd.read_csv(ROOT / "artifacts/published-model-split.csv").query(
        'split=="held-out"'
    )
    assert set(zip(expected["eval"], expected.item)) == {
        (i.eval_slug, i.name) for i in items
    }
    assert len(excluded) == 6116 and len(items) == 329
    runner = ReadoutEvalRunner(model, {}, layers=LAYERS, max_seq_len=512)
    sanity = runner.grade_model_correctness(
        [i for i in items if i.eval_slug == "multihop"][:6], hf_model_name=MODEL
    )
    assert sanity[MODEL].sum() >= 5, sanity
    normalizer = model._final_norm
    head_key = next(k for k in weights if k.endswith("lm_head.weight"))
    norm_key = next(
        k
        for k in weights
        if k.endswith(".norm.weight") and ".layers." not in k and ".visual." not in k
    )
    eps = getattr(normalizer, "variance_epsilon", getattr(normalizer, "eps", None))
    assert eps and model._logit_softcap is None and model._lm_head.bias is None
    meta = dict(
        excluded=sorted(map(int, excluded)),
        norm_class=type(normalizer).__name__,
        norm_module=type(normalizer).__module__,
        eps=eps,
        head_key=head_key,
        norm_key=norm_key,
        norm_shard=str(snap / weights[norm_key]),
        head_shard=str(snap / weights[head_key]),
        model=MODEL,
        revision=REV,
        known_correct=int(sanity[MODEL].sum()),
    )
    (BANK / "decoder.json").write_text(json.dumps(meta))
    for start in range(0, len(items), 24):
        path = BANK / f"eval-{start:03d}.pt"
        if not path.exists():
            data = runner.record_residuals(items[start : start + 24])
            assert all(
                torch.isfinite(x).all() and (x.abs().amax(-1) > 0).all()
                for x in data.residuals_L_dict_PN.values()
            )
            temp = path.with_suffix(".tmp")
            data.save(temp)
            temp.replace(path)
        print("Evaluation residuals", min(start + 24, len(items)), flush=True)
    (BANK / "eval.done").touch()
    prompts = json.loads((ROOT / "artifacts/prompts.json").read_text())
    hashes = pd.read_csv(
        ROOT / "artifacts/published-model-wikitext-tokens.csv"
    ).token_sha256.tolist()
    for start in range(0, 72, 8):
        path = BANK / f"wiki-{start:02d}.pt"
        if not path.exists():
            bank, ids = cache_positions(model, prompts[start : start + 8], LAYERS)
            assert [r["ids_sha256"] for r in ids] == hashes[start : start + 8]
            temp = path.with_suffix(".tmp")
            torch.save(bank, temp)
            temp.replace(path)
        print("Calibration residuals", start + 8, flush=True)
    (BANK / "wiki.done").touch()


if __name__ == "__main__":
    with staged_dispatch():
        collect()
