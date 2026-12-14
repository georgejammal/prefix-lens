"""Collect one Qwen layer at the pre-answer position of each matched prompt."""

import hashlib
import json
import os
from pathlib import Path

import torch
from h_prepare import pinned_revision
from jlens.hooks import ActivationRecorder
from lens_evals.eval_utils import single_token_ids, surface_forms
from workspace_lens import get_hf_model

MODEL = "Qwen/Qwen3.6-27B"
REV = "1cda14dd71a3f47115850eb790f416f165da1cb5"
LAYER = 32
ROOT = Path("..").resolve()
BANK = ROOT / "artifacts/selected-concept-v1"
OUT = ROOT / "results/selected-concept-v1"
HASH = "41385a85a02513bee4b48e3376ba364efdaa48b5bd6b1d89977723c6ef9d152e"


def load_rows():
    manifest = BANK / "pairs.jsonl"
    assert hashlib.sha256(manifest.read_bytes()).hexdigest() == HASH
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    assert len(rows) == 9340
    return rows


@torch.inference_mode()
def collect():
    rows = load_rows()
    assert torch.cuda.device_count() == 1
    memory = torch.cuda.get_device_properties(0).total_memory / 2**30
    resident = 24 if memory > 40 else 8
    assert memory >= 22
    mapping = {
        "model.embed_tokens": 0,
        "model.rotary_emb": 0,
        "model.norm": 0,
        "lm_head": 0,
    }
    mapping.update(
        {f"model.layers.{i}": 0 if i < resident else "cpu" for i in range(64)}
    )
    print(
        f"Loading {MODEL} on {torch.cuda.get_device_name()}, {resident} resident blocks",
        flush=True,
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
    for field in ("target", "answer", "other"):
        labels = {r[field]: r[field + "_ids"] for r in rows}
        assert all(
            single_token_ids(model.tokenizer, surface_forms(w)) == ids
            for w, ids in labels.items()
        )

    def forward(ids):
        lengths = torch.tensor([len(x) for x in ids], device=model.input_device)
        inputs = torch.nn.utils.rnn.pad_sequence(
            ids, batch_first=True, padding_value=0
        ).to(model.input_device)
        index = torch.arange(len(ids), device=model.input_device)
        with ActivationRecorder(model.layers, at=[LAYER]) as recorder:
            output = model.forward(inputs)
        state = recorder.activations[LAYER][index, lengths - 1]
        last = output.last_hidden_state[index, lengths - 1]
        logits = model._lm_head(last).float()
        assert torch.isfinite(state).all() and torch.isfinite(logits).all()
        return state.cpu(), logits.argmax(-1).cpu()

    batch_size = 16
    print("Model and token IDs verified; recording prompt batches", flush=True)
    for start in range(0, len(rows), 64):
        path = BANK / f"states-{start:05d}.pt"
        if path.exists():
            continue
        batch = rows[start : start + 64]
        states, answers = [], []
        for offset in range(0, len(batch), batch_size):
            chunk = batch[offset : offset + batch_size]
            ids = [model.encode(r["prompt"])[0].cpu() for r in chunk]
            h, y = forward(ids)
            if start == offset == 0:
                single, pred = forward(ids[:1])
                similarity = torch.nn.functional.cosine_similarity(
                    h[:1].float(), single.float()
                ).item()
                print(
                    f"Batched vs single state cosine {similarity:.6f}, answer IDs {int(y[0])}/{int(pred[0])}",
                    flush=True,
                )
                assert similarity > 0.995
            states.append(h)
            answers.append(y)
        tmp = path.with_suffix(".tmp")
        torch.save(
            dict(
                start=start,
                hash=HASH,
                layer=LAYER,
                h=torch.cat(states),
                greedy=torch.cat(answers),
            ),
            tmp,
        )
        tmp.replace(path)
        if start % 512 == 0 or start + 64 >= len(rows):
            print("Captured", min(start + 64, len(rows)), "of", len(rows), flush=True)
    (BANK / "collection.done").write_text(str(os.environ["SLURM_JOB_ID"]) + "\n")


if __name__ == "__main__":
    collect()
