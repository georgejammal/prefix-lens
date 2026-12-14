"""Capture the token-mixer and MLP writes at the published benchmark readout position."""

from contextlib import ExitStack
import json
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

import jpp_cli
from depth_collect import MODEL, REV
from depth_common import ROOT
from h_prepare import pinned_revision
from hlens.device import staged_dispatch
from lens_evals.readout_evals.readout_evals import _item_readout_and_candidates
from workspace_lens import get_hf_model

DEST = ROOT / "artifacts/component-readouts-v1"
REFERENCE = ROOT / "artifacts/hessian-all-v1"
PARTS = ("input", "mixer", "middle", "mlp", "output")


def capture(model, spec):
    pos = spec.readout_position
    ids = spec.input_ids_Int_1S
    records = {key: {} for key in PARTS}

    def record(key, layer, tensor):
        if isinstance(tensor, tuple):
            tensor = tensor[0]
        records[key][layer] = tensor[0, pos].detach().clone()

    def before(key, layer):
        def hook(module, args):
            record(key, layer, args[0])

        return hook

    def after(key, layer):
        def hook(module, args, result):
            record(key, layer, result)

        return hook

    with ExitStack() as hooks:
        for l, block in enumerate(model.layers):
            if l < 63:
                mixer = (
                    block.self_attn
                    if block.block_type == "full_attention"
                    else block.linear_attn
                )
                hooks.callback(
                    block.input_layernorm.register_forward_pre_hook(
                        before("input", l)
                    ).remove
                )
                hooks.callback(mixer.register_forward_hook(after("mixer", l)).remove)
                hooks.callback(
                    block.post_attention_layernorm.register_forward_pre_hook(
                        before("middle", l)
                    ).remove
                )
                hooks.callback(
                    block.mlp.down_proj.register_forward_hook(after("mlp", l)).remove
                )
            hooks.callback(block.register_forward_hook(after("output", l)).remove)
        model.forward(ids)
    greedy = int(model.unembed(records["output"].pop(63)).argmax())
    tensors = torch.stack(
        [torch.stack([records[key][l].cpu() for l in range(63)]) for key in PARTS]
    )
    h, mixer, middle, mlp, out = tensors
    if not torch.isfinite(tensors).all():
        raise ValueError("nonfinite activation")
    if not torch.equal(h + mixer, middle) or not torch.equal(middle + mlp, out):
        raise ValueError("measured component writes do not reconstruct the block")
    return tensors, ids[0, : pos + 1].tolist(), greedy


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    model = get_hf_model(
        MODEL,
        revision=REV,
        attn_implementation="sdpa",
        device_map="auto",
        max_memory={0: "30GiB", 1: "33GiB", "cpu": "20GiB"},
    )
    model._hf_model.eval().requires_grad_(False)
    assert pinned_revision(MODEL, model) == REV
    manifest = pd.read_csv(ROOT / "artifacts/published-model-split.csv")
    for split, source, count in (("fit", "fit", 80), ("eval", "held-out", 329)):
        _, items, _ = jpp_cli.load_items_and_exclusions(
            model,
            eval_data_dir="data/jlens/evaluations",
            correctness_csv="data/jlens/evaluations/model_correctness.csv",
            hf_model_name=MODEL,
            layers=list(range(63)),
            readout_max_seq_len=512,
            items_spec=source + ":0",
        )
        expected = manifest[manifest.split == source]
        assert len(items) == count and {(i.eval_slug, i.name) for i in items} == set(
            zip(expected["eval"], expected.item)
        )
        for start in range(0, count, 24):
            path = DEST / f"{split}-{start:03d}.pt"
            if path.exists():
                continue
            ref = torch.load(
                REFERENCE / path.name, map_location="cpu", weights_only=True, mmap=True
            )
            xs, prefixes, next_ids = [], [], []
            for j, item in enumerate(items[start : start + 24]):
                spec = _item_readout_and_candidates(model, item, 512)
                assert ref["keys"][j] == (item.eval_slug, item.name)
                assert (
                    ref["positions"][j] == spec.readout_position
                    and ref["labels"][j] == spec.candidate_ids_by_intermediate
                )
                x, prefix, next_id = capture(model, spec)
                cos = F.cosine_similarity(
                    x[-1].float(), ref["h"][:63, j, 0].float(), dim=-1
                )
                if float(cos.min()) < 0.99:
                    raise ValueError(
                        f"replay mismatch on {item.name}: {float(cos.min())}"
                    )
                xs.append(x)
                prefixes.append(prefix)
                next_ids.append(next_id)
            tmp = path.with_suffix(".tmp")
            torch.save(
                dict(
                    components=torch.stack(xs, dim=2),
                    keys=ref["keys"],
                    labels=ref["labels"],
                    prefixes=prefixes,
                    next_ids=next_ids,
                    parts=PARTS,
                ),
                tmp,
            )
            tmp.replace(path)
            print("saved", path.name, flush=True)
    (DEST / "done").touch()


if __name__ == "__main__":
    with staged_dispatch(), torch.no_grad():
        main()
