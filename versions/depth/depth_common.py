"""Shared paths and the checkpoint's own vocabulary decoder."""

import importlib
import json
from pathlib import Path

from safetensors import safe_open
import torch
from torch.nn import functional as F

ROOT = Path("..").resolve()
BANK = ROOT / "artifacts/depth-grid"
OUT = ROOT / "results/depth-grid"
PAPER = [8, 16, 24, 32, 40, 48, 56]
LAYERS = list(range(63))


def make_decoder():
    spec = json.loads((BANK / "decoder.json").read_text())

    def tensor(part):
        with safe_open(spec[part + "_shard"], framework="pt", device="cpu") as f:
            return f.get_tensor(spec[part + "_key"]).to("cuda", dtype=torch.bfloat16)

    head = tensor("head")
    norm = getattr(importlib.import_module(spec["norm_module"]), spec["norm_class"])(
        head.shape[-1], eps=spec["eps"]
    )
    norm.to(device="cuda", dtype=head.dtype).load_state_dict({"weight": tensor("norm")})
    norm.requires_grad_(False)

    def decode(h):
        return F.linear(norm(h.to(head.dtype)), head)

    return decode, spec
