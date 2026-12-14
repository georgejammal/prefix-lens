"""Project paths and frozen model identities. Jobs run in the J++ checkout."""

import hashlib, json, os
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STORE = Path(__file__).resolve().parents[1] / "cache" / HERE.name
OUT = ROOT / "results" / HERE.name
OLMO = "allenai/Olmo-3-7B-Instruct"
GEMMA = "google/gemma-3-4b-it"
CHECKPOINTS = {
    "olmo": ROOT
    / "hf/hub/models--allenai--Olmo-3-7B-Instruct/snapshots/6e5971d9eba42665f5bd5a0fcf047f299ce1dccc",
    "gemma": STORE.parent / "models/gemma-3-4b-it",
}
LAYERS = {"olmo": 31, "gemma": 33}


def digest(*files):
    return hashlib.sha256(b"".join((HERE / f).read_bytes() for f in files)).hexdigest()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    if path.suffix == ".json":
        tmp.write_text(json.dumps(data, allow_nan=False))
    else:
        torch.save(data, tmp)
    tmp.replace(path)


def read(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def start():
    assert torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    print("GPU", torch.cuda.get_device_name())
