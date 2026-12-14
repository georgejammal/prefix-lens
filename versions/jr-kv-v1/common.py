"""Shared, pinned data and model settings for J-Lens and R-Lens."""

import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "readout-ablation-v2"))
from settings import CAPTURE, COUNT, N, REV, STORAGE

DATA = STORAGE / HERE.name
OUT = ROOT / "results" / HERE.name
MODELS = {"qwen": "Qwen/Qwen3.6-27B", "olmo": "allenai/Olmo-3-7B-Instruct"}
MODES = {"J": "none", "R": "rlens"}
SHARDS = {"qwen": 4, "olmo": 2}
PROMPTS = ROOT / "artifacts/prompts.json"
PROMPT_SHA = "8dc1795b2656e4a25f868ab48ba7ba3c71d51f8f616280448440813e88797ac3"


def snapshot(kind):
    return (
        ROOT
        / "hf/hub"
        / ("models--" + MODELS[kind].replace("/", "--"))
        / "snapshots"
        / REV[kind]
    )


def shard_indices(kind, shard):
    width = 64 // SHARDS[kind]
    assert 0 <= shard < SHARDS[kind] and width * SHARDS[kind] == 64
    return list(range(shard * width, (shard + 1) * width))


def fit_id(kind, lens):
    files = [
        HERE / "common.py",
        HERE / "fit.py",
        Path(__file__).resolve().parents[2]
        / "third_party/jpp_lens/src/workspace_lens/fitting/jacobian_fitting.py",
        Path(__file__).resolve().parents[2]
        / "third_party/jpp_lens/src/workspace_lens/lrp/lrp.py",
    ]
    h = hashlib.sha256((REV[kind] + MODES[lens] + PROMPT_SHA).encode())
    for path in files:
        h.update(path.read_bytes())
    return h.hexdigest()


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(path)
