"""Collect seven prefix layers for the original fit split and verify archived overlaps."""

import json
import sys

import torch
from collect import open_model
from jlens.hooks import ActivationRecorder
from lens_evals.readout_evals.readout_eval_items import load_readout_eval_items
from lens_evals.readout_evals.readout_evals import _item_readout_and_candidates
from od_common import load, save
from settings import REV, ROOT, RUN, STORAGE, N, schedules
from torch.nn.functional import cosine_similarity


@torch.inference_mode()
def main(kind):
    source = (
        ROOT / "artifacts/hessian-all-v1"
        if kind == "qwen"
        else STORAGE / "olmo-depth-hessian-v1"
    )
    dest = STORAGE / "blind-prefix-v1" / "fit" / kind
    dest.mkdir(parents=True, exist_ok=True)
    layers = schedules(N[kind])["seven"]
    test = {
        (x["task"], x["item"]) for x in json.loads((RUN / f"{kind}.json").read_text())
    }
    prompts = {
        (x.eval_slug, x.name): x
        for x in load_readout_eval_items("data/jlens/evaluations")
    }
    seen = set()
    print("Loading", kind, flush=True)
    model = open_model(kind)
    model._hf_model.eval().requires_grad_(False)
    for path in sorted(source.glob("fit-*.pt")):
        batch = load(path)
        for start in range(0, len(batch["keys"]), 8):
            pending = []
            for j in range(start, min(start + 8, len(batch["keys"]))):
                key = tuple(batch["keys"][j])
                assert key not in seen and key not in test
                output = dest / f"{len(seen):03d}.pt"
                seen.add(key)
                spec = _item_readout_and_candidates(model, prompts[key], 512)
                last = int(batch["positions"][j])
                assert spec is not None and last == spec.readout_position
                labels = spec.candidate_ids_by_intermediate
                assert {k: list(v) for k, v in batch["labels"][j].items()} == labels
                ids = spec.input_ids_Int_1S[0, : last + 1].cpu()
                if output.is_file():
                    prior = load(output)
                    assert prior["ids"] == ids.tolist() and prior["layers"] == layers
                    assert prior["revision"] == REV[kind] and prior["labels"] == labels
                    continue
                pending.append((j, key, ids, labels, output))
            if not pending:
                continue
            padded = torch.nn.utils.rnn.pad_sequence(
                [r[2] for r in pending], batch_first=True
            )
            with ActivationRecorder(model.layers, at=layers) as rec:
                model.forward(padded.to(model.input_device))
            states = torch.stack(
                [rec.activations[l].to("cpu", torch.bfloat16) for l in layers]
            )
            assert torch.isfinite(states).all()
            for b, (j, key, ids, labels, output) in enumerate(pending):
                idx = [max(0, len(ids) - 1 - lag) for lag in (0, 1, 2, 4)]
                block = states[:, b, : len(ids)].contiguous()
                overlap = cosine_similarity(
                    block[:, idx].float(), batch["h"][layers, j].float(), dim=-1
                )
                assert overlap.min().item() > 0.95, (kind, key, overlap.min().item())
                save(
                    {
                        "task": key[0],
                        "item": key[1],
                        "ids": ids.tolist(),
                        "layers": layers,
                        "labels": labels,
                        "states": block,
                        "revision": REV[kind],
                        "overlap": float(overlap.min()),
                    },
                    output,
                )
            print("Captured", kind, len(seen), flush=True)
    assert len(seen) == {"qwen": 80, "olmo": 54}[kind]
    print("Finished calibration capture", kind, len(seen), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
