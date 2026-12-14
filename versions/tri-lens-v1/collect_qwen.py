"""Conditional replication. Run only arms passing the OLMo gate."""

from pathlib import Path
from contextlib import ExitStack
from itertools import groupby
from unittest.mock import patch
import time, hashlib
import torch
import torch.nn.functional as F
from common import ROOT, save, read
from collect_olmo import OUT, CACHE, HERE, WIKI, SHA, SOURCE, load, groups
from representation import signature, rms
from qcohort import prepare
from reader import Capture
from hlens.device import staged_dispatch


def group(seq):
    return torch.cat(
        [
            torch.stack(list(tensors)).cpu()
            for _, tensors in groupby(seq, key=lambda t: t.device)
        ]
    )


def bank(m, heads):
    assert hashlib.sha256(WIKI.read_bytes()).hexdigest() == SHA
    rows = m.tokenizer(
        load(WIKI), max_length=128, truncation=True, add_special_tokens=True
    ).input_ids
    assert len(rows) == 1000
    hist = torch.bincount(
        torch.tensor([v for row in rows for v in row]),
        minlength=m._lm_head.weight.size(0),
    )
    lookup = (hist > 0).long().cumsum(0) * (hist > 0).long()
    hg = groups(heads)
    means = {}
    live = {}
    with ExitStack() as stack:
        for j, picks in hg.items():
            a = m.layers[j].self_attn
            device = a.v_proj.weight.device
            select = torch.tensor(
                [h // a.num_key_value_groups for _, h in picks], device=device
            )
            D = a.head_dim
            means[j] = torch.zeros(int(lookup.max()) + 1, len(picks), D, device=device)

            def see(mod, inputs, v, j=j, select=select, D=D):
                live[j] = v.reshape(-1, v.size(-1) // D, D).index_select(1, select)

            stack.callback(a.v_proj.register_forward_hook(see).remove)
        for i in range(0, len(rows), 8):
            batch = rows[i : i + 8]
            ids = torch.nn.utils.rnn.pad_sequence(
                [torch.tensor(r) for r in batch], batch_first=True
            )
            valid = torch.cat(
                [
                    torch.arange(len(row)) + n * ids.size(1)
                    for n, row in enumerate(batch)
                ]
            )
            loc = lookup[ids.flatten()[valid]]
            m.forward(ids.to(m.input_device))
            for j, t in live.items():
                means[j].index_add_(
                    0, loc.to(t.device), t.index_select(0, valid.to(t.device)).float()
                )
            assert len(live) == len(hg)
            live.clear()
            if i % 200 == 0:
                print("WIKI", i)
    for j, buf in means.items():
        buf[1:] /= hist[hist > 0].to(buf.device)[:, None, None]
        assert torch.isfinite(buf).all() and buf[0].abs().max() == 0
    return dict(lookup=lookup, hist=hist, means={j: x.cpu() for j, x in means.items()})


def vectors(run, ids, hg, lookup, means):
    m = run.model
    writes = {}
    cap = Capture(m, list(range(len(run.bank))), list(hg))
    with ExitStack() as stack:
        stack.enter_context(cap.hooks())
        for j in hg:

            def record(mod, inputs, out, j=j):
                writes[j] = out[0, -1]

            stack.callback(
                m.layers[j].self_attn.o_proj.register_forward_hook(record).remove
            )
        m.forward(ids)
    keys = lookup[ids[0, :-1].cpu()] if means else None
    pieces = []
    for j, picks in hg.items():
        a = m.layers[j].self_attn
        q, k, v = cap.qkv[j]
        H, _, D = q.shape
        k = k.repeat_interleave(a.num_key_value_groups, 0)
        v = v.repeat_interleave(a.num_key_value_groups, 0)
        assert k.shape == v.shape == (H, ids.size(1), D)
        p = ((q.float() @ k.float().transpose(-2, -1)) * a.scaling).softmax(-1)
        full = (p @ v.float()).squeeze(1)
        past = (p[:, :, :-1] @ v[:, :-1].float()).squeeze(1)
        heads = [h for _, h in picks]
        centered = past.clone()
        if means:
            mu = means[j].index_select(0, keys.to(v.device)).transpose(0, 1)
            centered[heads] -= (p[heads, :, :-1] @ mu).squeeze(1)
        # The per-channel gate belongs to the current query. Apply it before W_o
        # for both the reference and centered contributions.
        gated = (torch.stack((full, past, centered)) * cap.gates[j]).to(v.dtype)
        out = torch.einsum(
            "xhd,ohd->xho", gated, a.o_proj.weight.view(-1, H, D)
        ).float()
        check = F.cosine_similarity(out[0].sum(0), writes[j].float(), dim=0)
        pieces.append((out[1:], check))
    writes, checks = [group(col) for col in zip(*pieces)]
    assert checks.min() > 0.98
    h = group([cap.states[j][-1] for j in cap.current]).to(run.device).float()
    z = (h[:, None] @ run.bank.transpose(1, 2)).squeeze(1)
    out = torch.empty(2, 64, h.size(-1), device=run.device)
    writes = writes.to(run.device)
    for i, (j, picks) in enumerate(hg.items()):
        out[:, [k for k, h in picks]] = rms(
            writes[i, :, [h for k, h in picks]] @ run.bank[j].T
        )
    assert torch.isfinite(out).all()
    return (
        z.cpu(),
        out.cpu(),
        checks.min(),
        (keys > 0).sum() if means else torch.tensor(0),
    )


@torch.no_grad()
def main():
    from edge import load_qwen
    from stock import staged_to

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    gate = load(HERE / "olmo_gate.json")
    assert gate["signature"] == load(OUT / "done.json")["signature"]
    arms = gate["qualified"]
    assert arms and set(arms) <= set(["context", "binding", "binding_skip", "implicit"])
    dest = OUT.parent / "qwen"
    source = ROOT / "results/concept-routing-v1/qwen"
    sig = signature(
        HERE / "collect_qwen.py",
        HERE / "qcohort.py",
        HERE / "same.json",
        HERE / "olmo_gate.json",
        WIKI,
        source / "plan.json",
        source / "manifest.json",
        *[SOURCE / (k + ".json") for k in ["fit", "official", "contrast"]],
    )
    path = CACHE.parent / "qwen" / sig
    print("PASS", arms, sig)
    run = load_qwen()
    m = run.model
    meta = prepare(m, run.mask.tolist())
    meta.update(arms=arms, signature=sig)
    hg = groups(meta["heads"])
    assert set(hg) <= set(run.blocks)
    t = time.monotonic()
    with staged_dispatch(), patch.object(torch.Tensor, "to", staged_to):
        lookup, means = None, {}
        if "context" in arms:
            if not (path / "means.pt").is_file():
                save(path / "means.pt", bank(m, meta["heads"]))
            d = read(path / "means.pt")
            lookup = d["lookup"]
            means = {
                j: x.to(m.layers[j].self_attn.v_proj.weight.device)
                for j, x in d["means"].items()
            }
            meta.update(wiki_tokens=int(d["hist"].sum()), types=int(lookup.max()))
            del d
        save(dest / "manifest.json", meta)
        for split, cases in meta["sets"].items():
            if split in ("dev", "fit") and not {"binding", "binding_skip"}.intersection(
                arms
            ):
                continue
            if split == "same_fit" and "implicit" not in arms:
                continue
            for i in range(0, len(cases), 16):
                file = path / f"{split}-{i:03d}.pt"
                if file.is_file():
                    continue
                batch = cases[i : i + 16]
                data = [
                    vectors(
                        run,
                        torch.tensor([c["ids"]], device=m.input_device),
                        hg,
                        lookup,
                        means,
                    )
                    for c in batch
                ]
                z, x, ck, hits = [torch.stack(col) for col in zip(*data)]
                save(
                    file,
                    dict(
                        signature=sig,
                        index=i,
                        items=[c["item"] for c in batch],
                        z=z,
                        x=x,
                        ck=ck,
                        hits=hits,
                    ),
                )
                print(
                    "SAVED",
                    split,
                    i + len(batch),
                    float(ck.min()),
                    time.monotonic() - t,
                )
    save(
        dest / "complete.json",
        dict(
            signature=sig,
            peak_gb=[
                torch.cuda.max_memory_allocated(i) / 1e9
                for i in range(torch.cuda.device_count())
            ],
        ),
    )
    print("COMPLETE")


if __name__ == "__main__":
    main()
