"""Load Qwen once, keeping the fourth GPU free for the readout worker."""

import os
import sys
from pathlib import Path

import torch
from capture import MODEL, REV
from workspace_lens import get_hf_model


def main():
    devices = torch.cuda.device_count()
    assert devices >= 2
    shared = os.environ.get("LIVE_SHARED_GPU") == "1"
    workers = devices if shared else devices - 1
    placement = {
        "model.embed_tokens": 0,
        "model.rotary_emb": 0,
        "model.norm": workers - 1,
        "lm_head": workers - 1,
    }
    if shared:
        if devices != 3:
            raise ValueError("the shared benchmark uses three 24 GiB GPUs")
        placement.update(
            {
                f"model.layers.{i}": 0 if i < 24 else 1 if i < 49 else 2
                for i in range(64)
            }
        )
    else:
        placement.update({f"model.layers.{i}": i * workers // 64 for i in range(64)})
    print(
        "Loading",
        MODEL,
        REV,
        [torch.cuda.get_device_name(i) for i in range(devices)],
        flush=True,
    )
    local = os.environ.get("LIVE_MODEL_DIR")
    if local and (Path(local) / "verified").read_text().strip() != REV:
        raise ValueError(
            "local checkpoint was not verified against the pinned revision"
        )
    model = get_hf_model(
        local or MODEL, revision=REV, attn_implementation="sdpa", device_map=placement
    )
    model._hf_model.eval().requires_grad_(False)
    print("Qwen loaded", flush=True)
    from bench import benchmark

    benchmark(model, devices - 1, sys.argv[1:])


if __name__ == "__main__":
    main()
