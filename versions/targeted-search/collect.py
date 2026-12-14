"""Capture only the visible prefix; keep the original archived current-token controls."""

import argparse
import json
import torch
from jlens.hooks import ActivationRecorder
from workspace_lens import get_hf_model
from h_prepare import pinned_revision
from depth_common import BANK
from od_common import load, save
from settings import CAPTURE, COUNT, N, REV, ROOT, RUN, STORAGE, schedules


def open_model(kind):
    if kind == "olmo":
        from meeting_olmo import open_model as open_olmo

        return open_olmo()
    name = "Qwen/Qwen3.6-27B"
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
        {f"model.layers.{i}": 0 if i < resident else "cpu" for i in range(64)}
    )
    model = get_hf_model(
        name,
        revision=REV[kind],
        attn_implementation="sdpa",
        device_map=mapping,
        offload_buffers=True,
    )
    assert pinned_revision(name, model) == REV[kind]
    return model


@torch.inference_mode()
def collect(kind):
    cases = json.loads((RUN / f"{kind}.json").read_text())
    model = open_model(kind)
    model._hf_model.eval().requires_grad_(False)
    n = N[kind]
    depths = sorted(set().union(*schedules(n).values()))
    near = (
        ROOT / "artifacts/hessian-all-v1"
        if kind == "qwen"
        else STORAGE / "olmo-depth-hessian-v1"
    )
    run = ROOT / "prompt-selected-run"
    if kind == "qwen":
        visible = {
            r["uid"]: r["text"]
            for r in json.loads((run / "visible-prompts.json").read_text())["released"]
        }
        keys = json.loads((run / "cache-index.json").read_text())["released"]
    i = 0
    for path in sorted(near.glob("eval-*.pt")):
        batch = load(path)
        base = load(BANK / path.name) if kind == "qwen" else None
        if base is not None:
            assert list(map(tuple, base["header"]["item_keys"])) == list(
                map(tuple, batch["keys"])
            )
        for start in range(0, len(batch["keys"]), 8):
            group = []
            for j in range(start, min(start + 8, len(batch["keys"]))):
                m = cases[i]
                task, item = batch["keys"][j]
                assert m["index"] == i and (m["task"], m["item"]) == (task, item)
                dest = CAPTURE / kind / f"{i:03d}.pt"
                i += 1
                if dest.exists():
                    continue
                if kind == "qwen":
                    assert keys[m["uid"]] == [task, item]
                    ids = model.encode(visible[m["uid"]])[0].cpu()
                    current = torch.stack(
                        [base["residuals_L_dict_PN"][l][j] for l in range(n)]
                    )
                else:
                    old = load(STORAGE / "olmo-multiway-v1/prefix" / dest.name)
                    assert tuple(old["key"]) == (task, item)
                    ids = torch.tensor(old["ids"], dtype=torch.long)
                    current = batch["h"][:n, j, 0]
                assert len(ids) == m["length"] == batch["positions"][j] + 1
                group.append((j, m, ids, current.contiguous(), dest))
            if not group:
                continue
            padded = torch.nn.utils.rnn.pad_sequence(
                [g[2] for g in group], batch_first=True
            )
            with ActivationRecorder(model.layers, at=depths) as recorder:
                model.forward(padded.to(model.input_device))
            h = torch.stack([recorder.activations[l].cpu().bfloat16() for l in depths])
            assert torch.isfinite(h).all()
            for b, (j, m, ids, current, dest) in enumerate(group):
                pos = len(ids) - 1
                lag = [max(0, pos - d) for d in (0, 1, 2, 4)]
                cosine = (
                    torch.nn.functional.cosine_similarity(
                        h[:, b, lag].float(), batch["h"][depths, j].float(), dim=-1
                    )
                    .min()
                    .item()
                )
                assert cosine > 0.95, (kind, m["uid"], cosine)
                record = dict(
                    **m,
                    ids=ids.tolist(),
                    layers=depths,
                    revision=REV[kind],
                    labels=batch["labels"][j],
                    past=h[:, b, :pos].contiguous(),
                    current=current.clone(),
                    cosine=cosine,
                )
                save(record, dest)
        print("Captured through", i, flush=True)
    assert len(cases) == i == COUNT[kind]
    assert all((CAPTURE / kind / f"{j:03d}.pt").is_file() for j in range(i))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=N)
    collect(p.parse_args().model)
