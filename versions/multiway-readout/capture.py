"""Collect the 60 prospectively written prompt prefixes without any target labels."""

import hashlib
import json
from pathlib import Path
import torch
from jlens.hooks import ActivationRecorder
from workspace_lens import get_hf_model
from h_prepare import pinned_revision

ROOT = Path("..").resolve()
BANK = ROOT / "prompt-selected-run"
DEST = ROOT / "artifacts/multiway-v1"
MODEL = "Qwen/Qwen3.6-27B"
REV = "1cda14dd71a3f47115850eb790f416f165da1cb5"


@torch.inference_mode()
def main():
    prompts = (BANK / "visible-prompts.json").read_bytes()
    fresh = json.loads(prompts)["fresh"]
    assert len(fresh) == len({x["uid"] for x in fresh}) == 60
    assert all(set(x) == {"uid", "text"} for x in fresh)
    DEST.mkdir(exist_ok=True)
    memory = torch.cuda.get_device_properties(0).total_memory / 2**30
    resident = 24 if memory > 40 else 8
    mapping = {
        "model.embed_tokens": 0,
        "model.rotary_emb": 0,
        "model.norm": 0,
        "lm_head": 0,
    }
    mapping.update(
        {f"model.layers.{l}": 0 if l < resident else "cpu" for l in range(64)}
    )
    print("Loading on", torch.cuda.get_device_name(), flush=True)
    model = get_hf_model(
        MODEL,
        revision=REV,
        attn_implementation="sdpa",
        device_map=mapping,
        offload_buffers=True,
    )
    model._hf_model.eval().requires_grad_(False)
    assert pinned_revision(MODEL, model) == REV

    def forward(seq):
        seq = [model.encode(text)[0].cpu() for text in seq]
        x = torch.nn.utils.rnn.pad_sequence(seq, batch_first=True, padding_value=0).to(
            model.input_device
        )
        pos = torch.tensor(
            [[max(0, len(ids) - 1 - lag) for lag in (0, 1, 2, 4)] for ids in seq]
        )
        with ActivationRecorder(model.layers, at=range(63)) as rec:
            model.forward(x)
        return torch.stack(
            [
                rec.activations[l][torch.arange(len(seq))[:, None], pos].cpu().float()
                for l in range(63)
            ]
        )

    digest = hashlib.sha256(prompts).hexdigest()
    for start in range(0, len(fresh), 10):
        path = DEST / f"fresh-{start:03}.pt"
        if path.exists():
            continue
        part = fresh[start : start + 10]
        h = forward([x["text"] for x in part])
        if start == 0:
            one = forward([part[0]["text"]])
            cos = torch.nn.functional.cosine_similarity(h[:, :1], one, dim=-1)
            print("Worst batch/single cosine", cos.min().item(), flush=True)
            assert cos.min() > 0.995
        assert (
            h.shape == (63, len(part), 4, 5120)
            and torch.isfinite(h).all()
            and (h.abs().amax(-1) > 0).all()
        )
        old = torch.load(
            ROOT / "artifacts/prompt-selected-v1" / path.name,
            map_location="cpu",
            weights_only=True,
        )
        assert old["uids"] == [x["uid"] for x in part] and old["digest"] == digest
        assert (
            torch.nn.functional.cosine_similarity(h[:, :, 0], old["h"], dim=-1).min()
            > 0.99
        )
        h[:, :, 0] = old["h"]
        tmp = path.with_suffix(".tmp")
        torch.save({"uids": [x["uid"] for x in part], "h": h, "digest": digest}, tmp)
        tmp.replace(path)
        print("Captured", start + len(part), flush=True)
    (DEST / "capture.done").write_text(digest)


if __name__ == "__main__":
    main()
