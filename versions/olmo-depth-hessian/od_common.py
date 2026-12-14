"""Pinned inputs, storage and cohort handling for the OLMo runs."""

import json
import os
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from huggingface_hub.constants import HF_HUB_CACHE
from safetensors import safe_open
from transformers.models.olmo3.modeling_olmo3 import Olmo3RMSNorm
from workspace_lens.utils import load_lens_file

from depth_common import ROOT
from meeting_olmo import MODEL, REV, TAG, PAPER

DATA = Path(__file__).resolve().parents[1] / "cache" / "olmo-depth-hessian-v1"
HESS = ROOT / "results/olmo-hessian-all-v1"
DEPTH = ROOT / "results/olmo-depth-grid-v1"
SNAP = Path(HF_HUB_CACHE) / "models--allenai--Olmo-3-7B-Instruct/snapshots" / REV
LAYERS = list(range(31))
SIZES = {"fit": 54, "eval": 227}


def load(path):
    return torch.load(path, map_location="cpu", mmap=True, weights_only=True)


def save(value, path):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("wb") as stream:
            torch.save(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def matrices():
    source = hf_hub_download(
        "danorel/Olmo-3-7B-Instruct-jpp-lens",
        "Olmo-3-7B-Instruct_jpp_lens.pt",
        revision="fd8f1d4e89e32081c722442d784bda70bf15170e",
        local_files_only=True,
    )
    lens = load_lens_file(source, hf_model_name=MODEL)
    assert sorted(lens.source_layers) == LAYERS
    return lens.jacobians_L_dict_FN


def decoder():
    meta = json.loads((DATA / "metadata.json").read_text())
    index = json.loads((SNAP / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]

    def read(key):
        with safe_open(SNAP / index[key], framework="pt", device="cpu") as f:
            return f.get_tensor(key).cuda()

    head = read("lm_head.weight")
    n = Olmo3RMSNorm(
        head.shape[1],
        eps=json.loads((SNAP / "config.json").read_text())["rms_norm_eps"],
    ).to("cuda", dtype=head.dtype)
    n.load_state_dict({"weight": read("model.norm.weight")})
    n.requires_grad_(False)
    return lambda x: torch.nn.functional.linear(n(x.to(head.dtype)), head), meta


def cohort(layer, splits=("fit", "eval")):
    vec, keys, labels, positions = [], [], [], []
    for kind in splits:
        start = len(keys)
        for path in sorted(DATA.glob(kind + "-*.pt")):
            b = load(path)
            vec.append(b["h"][layer].float())
            keys.extend((kind, *k) for k in b["keys"])
            labels.extend(b["labels"])
            positions.extend(b["positions"])
        assert len(keys) - start == SIZES[kind]
    assert len({k[1:] for k in keys}) == len(keys)
    return torch.cat(vec), keys, labels, torch.tensor(positions)
