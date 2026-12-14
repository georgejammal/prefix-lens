"""Capture OLMo states only through the benchmark's designated readout token."""

import json

import torch
from jlens.hooks import ActivationRecorder
from meeting_olmo import items_for, open_model
from od_common import DATA, LAYERS, MODEL, REV, load, save

# OLMo counterparts of Qwen's 16 roughly equally spaced prefix depths.
PREFIX_DEPTHS = list(range(1, 30, 2)) + [30]
PREFIX = DATA.parent / "olmo-multiway-v1" / "prefix"


def archive(split):
    for path in sorted(DATA.glob(f"{split}-*.pt")):
        batch = load(path)
        for i, key in enumerate(batch["keys"]):
            yield (
                tuple(key),
                batch["positions"][i],
                batch["labels"][i],
                batch["h"][: len(LAYERS), i],
            )


@torch.inference_mode()
def main():
    model = open_model()
    model._hf_model.eval().requires_grad_(False)
    prompts, mask = items_for(model)
    meta = json.loads((DATA / "metadata.json").read_text())
    assert (
        meta["model"] == MODEL
        and meta["revision"] == REV
        and set(meta["excluded"]) == set(mask)
    )
    tokens = {(task, item): ids for task, item, ids, _ in prompts}
    assert len(tokens) == 227
    seen = set()
    for index, (key, pos, _, near) in enumerate(archive("eval")):
        assert key not in seen
        seen.add(key)
        ids = tokens[key]
        assert len(ids) == pos + 1 and len(ids) > 1
        dest = PREFIX / f"{index:03d}.pt"
        if dest.exists():
            continue
        with ActivationRecorder(model.layers, at=PREFIX_DEPTHS) as rec:
            model.forward(torch.tensor([ids], device=model.input_device))
        raw = torch.stack([rec.activations[l][0].cpu() for l in PREFIX_DEPTHS])
        slots = [max(0, pos - d) for d in (0, 1, 2, 4)]
        agreement = (
            torch.nn.functional.cosine_similarity(
                raw[:, slots].float(), near[PREFIX_DEPTHS].float(), dim=-1
            )
            .min()
            .item()
        )
        assert agreement > 0.99, (key, agreement)
        save(
            dict(
                key=key,
                ids=ids,
                h=raw.contiguous(),
                depths=PREFIX_DEPTHS,
                cosine=agreement,
            ),
            dest,
        )
        if index % 32 == 0:
            print(
                "Captured", index + 1, key, "min overlap cosine", agreement, flush=True
            )
    assert seen == set(tokens)
    print("Captured all", len(seen), "held-out prefixes", flush=True)


if __name__ == "__main__":
    main()
