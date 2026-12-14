"""Evaluate Prefix Lens on the frozen five-task readout benchmark."""

import argparse
import json
import sys
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM

from prefix_lens import layer_pools, read_step, transfer

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "benchmark"
sys.path.insert(0, str(ROOT / "third_party/jpp_lens/src"))
from jlens import from_hf
from workspace_lens.utils import load_lens_file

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


def load(kind, seven=False):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The full benchmark needs BF16-capable CUDA GPUs")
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
    hf = AutoModelForCausalLM.from_pretrained(
        name,
        revision=revision,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map=placement,
    )
    # Inputs and target aliases are already tokenized in the benchmark.
    model = from_hf(hf, tokenizer=None, force_bos=False)
    device = model._lm_head.weight.device
    path = hf_hub_download(repo, filename, revision=lens_revision)
    lens = load_lens_file(path, hf_model_name=name)
    layers, _ = layer_pools(model, seven)
    maps = {j: lens.jacobians_L_dict_FN[j].to(device, torch.float32) for j in layers}
    mask = json.loads((DATA / "vocabulary-mask.json").read_text())[kind]
    return model, maps, torch.tensor(mask, device=device, dtype=torch.long)


def best_ranks(batches, labels):
    """The highest accepted score wins. Ties at rank ten count as hits."""
    ranks = []
    for scores in batches:
        best = torch.stack([scores[:, ids].amax(1) for ids in labels.values()])
        if not torch.isfinite(best).all():
            raise ValueError("Invalid logits or all accepted IDs are masked")
        ranks.append(
            torch.stack([1 + (scores > b[:, None]).sum(1).min() for b in best])
        )
    return torch.stack(ranks).amin(0).tolist()


def summarize(rows):
    tasks = defaultdict(list)
    for row in rows:
        tasks[row["task"]].append(np.mean([rank <= 10 for rank in row["ranks"]]))
    result = {task: float(np.mean(hits) * 100) for task, hits in tasks.items()}
    result["macro"] = float(np.mean(list(result.values())))
    return result


@torch.no_grad()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model", choices=MODELS)
    cli.add_argument("--layers", choices=("all", "7"), default="all")
    cli.add_argument("--budget", type=int, default=1000)
    cli.add_argument("--output", type=Path, help="Save per-prompt best ranks as JSON")
    args = cli.parse_args()
    if args.budget <= 0:
        cli.error("--budget must be positive")
    torch.set_float32_matmul_precision("highest")
    seven = args.layers == "7"
    model, maps, mask = load(args.model, seven)
    cases = json.loads((DATA / f"{args.model}.json").read_text())
    rows = []
    sharded = model.input_device != model._lm_head.weight.device
    with staged_dispatch() if sharded else nullcontext():
        for case in cases:
            ids = torch.tensor([case["ids"]], device=model.input_device)
            cache = model._hf_model(
                input_ids=ids[:, :-1], use_cache=True, logits_to_keep=1
            ).past_key_values
            _, readout = read_step(
                model,
                maps,
                ids[:, -1:],
                cache,
                index=case["index"],
                budget=args.budget,
                seven=seven,
            )
            # Labels enter only after every readout vector has been fixed.
            ranks = best_ranks(readout.logits(model, mask), case["labels"])
            rows.append(
                {
                    "task": case["task"],
                    "item": case["item"],
                    "targets": list(case["labels"]),
                    "distinct": len(readout.coords),
                    "ranks": ranks,
                }
            )
            if len(rows) % 25 == 0:
                print(f"{len(rows)}/{len(cases)} prompts", flush=True)
    summary = summarize(rows)
    print(json.dumps(summary, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "model": args.model,
            "layers": args.layers,
            "budget": args.budget,
            "recall10": summary,
            "prompts": rows,
        }
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
