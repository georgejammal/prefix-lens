"""Load the all-layer Prefix Lens reader and frozen upstream maps."""

import os
import hashlib
import json
import sys
from contextlib import contextmanager, nullcontext
from pathlib import Path
from unittest.mock import patch

import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

from safetensors.torch import load_file
from lens.reader import (
    FeatureBank,
    PrefixLens,
    PrefixInteraction,
    transfer,
)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "benchmark"
sys.path.insert(0, str(ROOT / "third_party/jpp_lens/src"))
from jlens import from_hf
from workspace_lens.utils import load_lens_file

GEMMA_READY = Path(os.environ.get("IP_GEMMA_READY", "gemma-ready.json"))
GEMMA = "google/gemma-4-31B"
MODELS = {
    "gemma": (
        GEMMA,
        "5bbc2fb1c1b2c611d06e3d9f23c170ba21659d89",
        "koayon/jpp-lenses",
        "gemma-4-31b/lens.pt",
        "237dab6ea0e611d964bf407f13ba1655f1a6ae43",
    ),
    "qwen": (
        "Qwen/Qwen3.6-27B",
        "1cda14dd71a3f47115850eb790f416f165da1cb5",
        "koayon/jpp-lenses",
        "qwen3.6-27b/lens.pt",
        "237dab6ea0e611d964bf407f13ba1655f1a6ae43",
    ),
    "olmo": (
        "allenai/Olmo-3-7B-Instruct",
        "6e5971d9eba42665f5bd5a0fcf047f299ce1dccc",
        "danorel/Olmo-3-7B-Instruct-jpp-lens",
        "Olmo-3-7B-Instruct_jpp_lens.pt",
        "fd8f1d4e89e32081c722442d784bda70bf15170e",
    ),
}


@contextmanager
def staged_dispatch():
    """Use the same host path for Accelerate's transfers between Qwen shards."""
    from accelerate import hooks
    from accelerate.utils import operations

    original = operations.send_to_device

    def send(value, device, non_blocking=False, skip_keys=None):
        if torch.is_tensor(value) and value.is_cuda:
            return transfer(value, device)
        return original(value, device, non_blocking=non_blocking, skip_keys=skip_keys)

    with (
        patch.object(operations, "send_to_device", send),
        patch.object(hooks, "send_to_device", send),
    ):
        yield


def load_gemma():
    # The published 31B checkpoint is multimodal. Only its text decoder is used.
    from transformers import Gemma4ForConditionalGeneration

    if not GEMMA_READY.is_file():
        raise FileNotFoundError(
            "Set IP_GEMMA_READY to the Gemma snapshot manifest described in experiments/README.md"
        )
    cfg = json.loads(GEMMA_READY.read_text())
    if cfg["revision"] != MODELS["gemma"][1] or MODELS["gemma"][4] not in cfg["lens"]:
        raise ValueError("Gemma checkpoint or J++ map revision does not match")
    if torch.cuda.device_count() not in (2, 3, 4):
        raise ValueError("Gemma requires two to four visible GPUs")
    p = "model.language_model."
    mapping = {
        "model.vision_tower": 1,
        "model.embed_vision": 1,
        p + "embed_tokens": 0,
        p + "rotary_emb": 0,
        p + "norm": 0,
        "lm_head": 0,
    }
    if torch.cuda.device_count() == 3:
        # Reserve space for tied embeddings and the maps on the first 24 GiB card.
        cuts = (
            [14, 37]
            if torch.cuda.get_device_properties(0).total_memory <= 25 * 2**30
            else [15, 38]
        )
        mapping.update(
            {p + f"layers.{j}": sum(j >= k for k in cuts) for j in range(60)}
        )
        mapping["model.vision_tower"] = 2
        mapping["model.embed_vision"] = 2
    elif torch.cuda.device_count() == 4:
        mapping.update(
            {p + f"layers.{j}": sum(j >= k for k in [9, 26, 43]) for j in range(60)}
        )
        mapping["model.vision_tower"] = 3
        mapping["model.embed_vision"] = 3
    else:
        mapping.update({p + f"layers.{j}": int(j >= 26) for j in range(60)})
    print("Gemma checkpoint", cfg["revision"], flush=True)
    hf = Gemma4ForConditionalGeneration.from_pretrained(
        cfg["model"],
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map=mapping,
        local_files_only=True,
    ).eval()
    tok = AutoTokenizer.from_pretrained(cfg["model"], local_files_only=True)
    m = from_hf(hf, tokenizer=tok)
    print("TEXT ready", m, flush=True)
    lens = load_lens_file(cfg["lens"], hf_model_name=GEMMA)
    maps = {
        int(j): w.to(m._lm_head.weight.device, torch.float32)
        for j, w in lens.jacobians_L_dict_FN.items()
    }
    if sorted(maps) != list(range(59)):
        raise ValueError("Expected all 59 intermediate maps for Gemma")
    return m, maps


def masks_for(kind, model):
    """Use the same vocabulary exclusions as the corresponding Slurm evaluation."""
    if kind != "gemma":
        return data(kind, "masks")
    from lens_evals.eval_utils import (
        ORDER_OPS_SYNONYMS,
        all_non_semantic_token_ids,
        candidate_token_ids,
    )

    tok = model.tokenizer
    excluded = all_non_semantic_token_ids(tok, model._lm_head.weight.size(0))
    spare = {
        token
        for word in ORDER_OPS_SYNONYMS
        for token in candidate_token_ids(tok, str(word), expand_order_ops_synonyms=True)
    }
    return {"general": sorted(excluded), "arithmetic": sorted(excluded - spare)}


def load_features(kind, *, calibration=False):
    """Load pinned model and frozen maps. Extra calibration inputs never reach inference."""
    if not torch.cuda.is_available() or (
        not torch.cuda.is_bf16_supported() and not os.getenv("IP_VOLTA")
    ):
        raise RuntimeError("The full benchmark needs BF16-capable CUDA GPUs")
    if kind == "gemma":
        model, maps = load_gemma()
        return make_bank(kind, model, maps, calibration)
    name, revision, repo, filename, lens_revision = MODELS[kind]
    placement = {"": 0}
    if kind == "qwen" and torch.cuda.device_count() >= 2:
        placement = {
            "model.embed_tokens": 0,
            "model.rotary_emb": 0,
            "model.norm": 1,
            "lm_head": 1,
        }
        placement.update({f"model.layers.{j}": int(j >= 36) for j in range(64)})
    if kind == "qwen" and torch.cuda.device_count() == 4:
        placement.update({"model.norm": 3, "lm_head": 3})
        placement.update(
            {f"model.layers.{j}": sum(j >= k for k in [17, 35, 53]) for j in range(64)}
        )
    if kind == "qwen" and torch.cuda.device_count() == 3:
        placement.update({"model.norm": 2, "lm_head": 2})
        placement.update(
            {f"model.layers.{j}": sum(j >= k for k in [22, 48]) for j in range(64)}
        )
    hf = AutoModelForCausalLM.from_pretrained(
        name,
        revision=revision,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map=placement,
    )
    hf.eval().requires_grad_(False)
    # Inputs and target aliases are already tokenized in the benchmark.
    model = from_hf(hf, tokenizer=None, force_bos=False)
    device = model._lm_head.weight.device
    path = hf_hub_download(repo, filename, revision=lens_revision)
    lens = load_lens_file(path, hf_model_name=name)
    budget = len(model.layers) - 1
    if budget != {"olmo": 31, "qwen": 63}[kind]:
        raise ValueError("Unexpected model depth")
    if set(lens.jacobians_L_dict_FN) != set(range(budget)):
        raise ValueError("The checkpoint must provide every intermediate layer map")
    maps = {
        j: lens.jacobians_L_dict_FN[j].to(device, torch.float32) for j in range(budget)
    }
    return make_bank(kind, model, maps, calibration)


def make_bank(kind, model, maps, calibration):
    budget = len(model.layers) - 1
    order = data(kind, "heads")
    if len(order) != budget:
        raise ValueError(
            "The frozen head order must match the full J++ projection count"
        )
    if calibration:
        # Reproduce the original fit of the shared factors. No additional lists
        # are decoded during training or exposed to the evaluation procedure.
        order += data(kind, "calibration")["extra_heads"]
    return FeatureBank(model, maps, order)


def data(kind, name):
    return json.loads((DATA / kind / (name + ".json")).read_text(encoding="utf-8"))


def dispatch(model):
    """Keep transfers consistent on split Qwen models."""
    if model.input_device != model._lm_head.weight.device or hasattr(
        model.layers[0], "layer_scalar"
    ):
        return staged_dispatch()
    return nullcontext()


def load(kind, checkpoint=None):
    """Load only the fitted Prefix Lens factors for this model."""
    path = (
        Path(checkpoint)
        if checkpoint is not None
        else ROOT / "weights" / f"{kind}.safetensors"
    )
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Fit with python fit.py {kind} or supply --checkpoint."
        )
    meta = json.loads((ROOT / "weights" / f"{kind}.json").read_text())
    if (
        checkpoint is None
        and hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"]
    ):
        raise ValueError("The bundled Prefix Lens checkpoint has changed")
    params = load_file(str(path), device="cpu")
    interaction = PrefixInteraction(meta["width"])
    interaction.load_state_dict(params, strict=True)
    if not all(torch.isfinite(p).all() for p in interaction.parameters()):
        raise ValueError("Nonfinite weights")
    features = load_features(kind)
    device = features.model._lm_head.weight.device
    return PrefixLens(features, interaction.to(device))
