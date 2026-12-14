"""Evaluate seven-layer J++ on the saved token prefixes or archived activations."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from torch.nn import functional as F

from search import evaluate, search_prefix

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "third_party/jpp_lens/src"))
from jlens.hooks import ActivationRecorder
from workspace_lens import get_hf_model
from workspace_lens.utils import load_lens_file

# Pinned model and lens snapshots used to produce the published rank tables.
MODELS = {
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


def project(states, maps, head, gain, excluded):
    """Make one vocabulary-score row per (position, layer), in that order."""
    transported = torch.stack(
        [h @ matrix.T for h, matrix in zip(states, maps, strict=True)]
    )
    rows = transported.transpose(0, 1).reshape(-1, head.shape[1])
    rows = rows * torch.rsqrt(rows.square().mean(-1, keepdim=True) + 1e-12)
    scores = F.linear(rows * gain, head)
    return scores.index_fill_(1, excluded, -torch.inf)


@torch.inference_mode()
def main(args):
    torch.set_float32_matmul_precision("highest")
    kind = args.model
    name, revision, lens_repo, filename, lens_revision = MODELS[kind]
    model = get_hf_model(
        name, revision=revision, device_map=args.device_map, attn_implementation="sdpa"
    )
    model._hf_model.eval()
    head = model._lm_head.weight.detach().to("cuda", torch.float32)
    gain = model._final_norm.weight.detach().to("cuda", torch.float32)
    if kind == "qwen":
        gain = 1 + gain  # Qwen stores its RMSNorm gain as an offset from one.
    layers = [k * (8 if kind == "qwen" else 4) for k in range(1, 8)]
    lens = load_lens_file(
        hf_hub_download(lens_repo, filename, revision=lens_revision), hf_model_name=name
    )
    maps = [lens.jacobians_L_dict_FN[l].to("cuda", torch.float32) for l in layers]
    del lens
    masks = json.loads((HERE / "vocabulary-mask.json").read_text())
    excluded = torch.tensor(masks[kind], device="cuda", dtype=torch.long)
    out = args.output / kind
    out.mkdir(parents=True, exist_ok=True)
    cases = json.loads((ROOT / "benchmark" / f"{kind}.json").read_text())
    for case in cases:
        index = case["index"]
        if args.item is not None and index != args.item:
            continue
        ids = case["ids"]
        if args.captures:
            frozen = torch.load(
                args.captures / kind / f"{index:03}.pt",
                map_location="cpu",
                mmap=True,
                weights_only=True,
            )
            assert frozen["ids"] == ids and frozen["revision"] == revision
            assert frozen["labels"] == case["labels"] and frozen["item"] == case["item"]
            indices = [frozen["layers"].index(layer) for layer in layers]
            states = torch.cat(
                [frozen["past"][indices], frozen["current"][indices, None]], dim=1
            )
        else:
            with ActivationRecorder(model.layers, at=layers) as recorded:
                model.forward(torch.tensor([ids], device=model.input_device))
                states = torch.stack(
                    [
                        recorded.activations[l][0].to("cpu", torch.bfloat16)
                        for l in layers
                    ]
                )
        scores = project(states.to("cuda", torch.float32), maps, head, gain, excluded)
        coords = [(p, layer) for p in range(len(ids)) for layer in layers]
        meta = dict(
            case,
            layers=layers,
            model=kind,
            revision=revision,
            cutoff_position=len(ids) - 1,
        )
        if args.prefix_only:
            winners = {
                target: search_prefix(scores, coords, forms, early_stop=args.early_stop)
                for target, forms in case["labels"].items()
            }
            result = {"meta": meta, "early_stop": args.early_stop, "winners": winners}
            (out / f"{index:03}.json").write_text(json.dumps(result) + "\n")
            continue
        # The ablation tables need the ranks of later rounds even after a hit.
        arrays = evaluate(scores, coords, len(ids) - 1, case["labels"])
        np.savez_compressed(out / f"{index:03}.npz", meta=json.dumps(meta), **arrays)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--device-map", default="auto", help="Transformers model placement."
    )
    parser.add_argument(
        "--captures", type=Path, help="Optional original frozen capture directory."
    )
    parser.add_argument("--item", type=int, help="Run one zero-based manifest index.")
    parser.add_argument(
        "--prefix-only",
        action="store_true",
        help="Save one winning readout per target and stop after a rank-1 round.",
    )
    parser.add_argument(
        "--no-early-stop",
        dest="early_stop",
        action="store_false",
        help="Always search through six states in --prefix-only mode.",
    )
    args = parser.parse_args()
    if not args.early_stop and not args.prefix_only:
        parser.error("--no-early-stop requires --prefix-only")
    main(args)
