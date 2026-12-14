"""Capture 16 evenly spaced depths at every token visible to the current readout."""

import hashlib
import json
import torch
from jlens.hooks import ActivationRecorder
from workspace_lens import get_hf_model
from h_prepare import pinned_revision
from prepare import RUN, DATA
from capture import MODEL, REV

DEPTHS = list(range(3, 60, 4)) + [62]


@torch.inference_mode()
def main():
    source = (RUN / "visible-prompts.json").read_bytes()
    obj = json.loads(source)
    rows = [r for group in ("fit", "fresh", "released") for r in obj[group]]
    bank = DATA / "prefix"
    bank.mkdir(exist_ok=True)
    resident = (
        24 if torch.cuda.get_device_properties(0).total_memory / 2**30 > 40 else 8
    )
    mapping = {
        "model.embed_tokens": 0,
        "model.rotary_emb": 0,
        "model.norm": 0,
        "lm_head": 0,
    }
    mapping.update(
        {f"model.layers.{l}": 0 if l < resident else "cpu" for l in range(64)}
    )
    model = get_hf_model(
        MODEL,
        revision=REV,
        attn_implementation="sdpa",
        device_map=mapping,
        offload_buffers=True,
    )
    model._hf_model.eval().requires_grad_(False)
    assert pinned_revision(MODEL, model) == REV
    for start in range(0, len(rows), 10):
        part = rows[start : start + 10]
        path = bank / f"batch-{start:03d}.pt"
        if path.exists():
            continue
        seq = [model.encode(r["text"])[0].cpu() for r in part]
        assert min(map(len, seq)) > 1
        padded = torch.nn.utils.rnn.pad_sequence(
            seq, batch_first=True, padding_value=0
        ).to(model.input_device)
        with ActivationRecorder(model.layers, at=DEPTHS) as rec:
            model.forward(padded)
        tensor = torch.stack([rec.activations[l].cpu().bfloat16() for l in DEPTHS])
        assert torch.isfinite(tensor).all()
        saved = [tensor[:, i, : len(ids)].contiguous() for i, ids in enumerate(seq)]
        if start == 0:
            with ActivationRecorder(model.layers, at=DEPTHS) as one:
                model.forward(seq[0][None].to(model.input_device))
            solo = torch.stack([one.activations[l][0].cpu().float() for l in DEPTHS])
            cosine = (
                torch.nn.functional.cosine_similarity(solo, saved[0].float(), dim=-1)
                .min()
                .item()
            )
            print("Single/batch cosine", cosine, flush=True)
            assert cosine > 0.985
        tmp = path.with_suffix(".tmp")
        torch.save(
            {
                "uids": [r["uid"] for r in part],
                "states": saved,
                "depths": DEPTHS,
                "lens": REV,
            },
            tmp,
        )
        tmp.replace(path)
        if start % 60 == 0:
            print("Prefix capture", start + len(part), flush=True)
    (bank / "done").write_text(hashlib.sha256(source).hexdigest())


if __name__ == "__main__":
    main()
