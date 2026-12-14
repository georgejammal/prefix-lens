"""Qwen3.6-27B. Capture 15 eligible full-attention blocks and calibrate their activation clusters."""

from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import gc, time, hashlib, json
import torch, numpy as np
import torch.nn.functional as F
from hlens.device import staged_dispatch, gpu_transfer
from lens_evals.readout_evals.readout_evals import (
    _item_readout_and_candidates,
    ReadoutEvalRunner,
)
from lens_evals.readout_evals.readout_eval_items import (
    load_recipe_items,
    split_fitting_items,
)
from workspace_lens.routing.router import ActivationRouterCollection
from common import ROOT, STORE, save, read
from representation import representations, signature
from screen import commit
from train import decode
from wiki import SHA

DIR = ROOT / "results/concept-routing-v1/qwen"
CACHE = STORE.parent / "concept-routing-v1/qwen"
BLOCKS = list(range(3, 63, 4))
HERE = Path(__file__).resolve().parent


def prepare(m):
    cohort = json.loads((ROOT / "results/figure1-all-v1/qwen/cohort.json").read_text())
    runner = ReadoutEvalRunner(m, {}, layers=list(range(8, 64, 8)))
    fit, test = split_fitting_items(runner.scoreable_items(load_recipe_items()), seed=0)
    assert (len(fit), len(test)) == (80, 329)
    meta = {"mask": cohort["mask"], "blocks": BLOCKS}
    for split, items in [("dev", fit), ("test", test)]:
        cases = []
        for i, c in enumerate(items):
            row = _item_readout_and_candidates(m, c, 512)
            ids = row.input_ids_Int_1S[0, : row.readout_position + 1].tolist()
            labels = row.candidate_ids_by_intermediate
            if split == "test":
                assert (
                    cohort["ids"][i] == ids
                    and c.name == cohort["cases"][i]["item"]
                    and c.eval_slug == cohort["cases"][i]["task"]
                )
                assert {k: sorted(v) for k, v in cohort["targets"][i].items()} == {
                    k: sorted(v) for k, v in labels.items()
                }
                labels = cohort["targets"][i]
            assert all(set(u) - set(cohort["mask"]) for u in labels.values())
            cases.append(
                dict(index=i, task=c.eval_slug, item=c.name, ids=ids, labels=labels)
            )
        meta[split] = cases
        print("SPLIT", split, len(cases), sum(len(c["labels"]) for c in cases))
    assert not {(c["task"], c["item"]) for c in meta["dev"]} & {
        (c["task"], c["item"]) for c in meta["test"]
    }
    save(DIR / "manifest.json", meta)
    return meta


def q_features(m, ids, cap, blocks):
    mid = {}
    writes = {}
    mlp = {}
    with ExitStack() as stack:
        stack.enter_context(cap.hooks())
        for j in blocks:
            b = m.layers[j]

            def see_mid(mod, inputs, j=j):
                mid[j] = inputs[0][0, -1]

            def see_att(mod, inputs, output, j=j):
                writes[j] = output[0, -1]

            def see_mlp(mod, inputs, output, j=j):
                mlp[j] = output[0, -1]

            stack.callback(
                b.post_attention_layernorm.register_forward_pre_hook(see_mid).remove
            )
            stack.callback(b.self_attn.o_proj.register_forward_hook(see_att).remove)
            stack.callback(b.mlp.register_forward_hook(see_mlp).remove)
        m.forward(ids)
    checks = []
    pieces = []
    for j in blocks:
        b = m.layers[j]
        a = b.self_attn
        q, k, v = cap.qkv[j]
        H, _, D = q.shape
        assert (
            k.size(1) == ids.size(1) and q.size(0) == k.size(0) * a.num_key_value_groups
        )
        k = k.repeat_interleave(a.num_key_value_groups, dim=0)
        v = v.repeat_interleave(a.num_key_value_groups, dim=0)
        p = ((q.float() @ k.float().transpose(-2, -1)) * a.scaling).softmax(-1)
        allv = (p @ v.float()).squeeze(1)
        pastv = (p[:, :, :-1] @ v[:, :-1].float()).squeeze(1)
        # Native output gate belongs to the current query, applied separately for each query head.
        g = cap.gates[j]
        assert g.shape == (H, D) and a.o_proj.bias is None
        fd, contrib = (
            torch.einsum(
                "xhd,ohd->xho",
                (torch.stack([allv, pastv]) * g).to(v.dtype),
                a.o_proj.weight.view(-1, H, D),
            )
            .float()
            .unbind()
        )
        z = mid[j]
        inputs = torch.cat([z[None], (z.float() - contrib).to(z.dtype)])
        resp = b.mlp(b.post_attention_layernorm(inputs)).float()
        delta = resp[0] - resp[1:]
        check = torch.stack(
            [
                F.cosine_similarity(fd.sum(0), writes[j].float(), dim=0),
                F.cosine_similarity(resp[0], mlp[j].float(), dim=0),
            ]
        )
        strength = contrib.norm(dim=-1) * p[:, 0, 1:-1].norm(dim=-1)
        pieces.append((contrib, delta, check, strength))

    # Group transfers by device to avoid one host round trip per head.
    def group(seq):
        from itertools import groupby

        return torch.cat(
            [
                torch.stack(list(tensors)).cpu()
                for _, tensors in groupby(seq, key=lambda t: t.device)
            ]
        )

    c, d, check, strength = [group(col) for col in zip(*pieces)]
    h = group([cap.states[j][-1] for j in cap.current])
    assert check.min() > 0.98 and torch.isfinite(d).all(), check.amin(0)
    return h, c, d, check.amin(0), strength


def qwiki(m):
    raw = (ROOT / "artifacts/prompts.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SHA
    prompts = json.loads(raw)
    rows = m.tokenizer(
        prompts, max_length=128, truncation=True, add_special_tokens=True
    ).input_ids
    assert len(rows) == 1000 and all(
        m.encode(prompts[k], max_length=128)[0].tolist() == rows[k] for k in [0, 1, 999]
    )
    rows = [r for r in rows if len(r) > 17]
    total = sum(len(row) - 17 for row in rows)
    print("WIKI", len(rows), total)
    bank = torch.empty(
        len(BLOCKS), total, m.d_model, dtype=torch.bfloat16, device="cpu"
    )
    live = {}
    with ExitStack() as stack:
        for j in BLOCKS:

            def put(mod, inp, out, j=j):
                live[j] = out[0] if isinstance(out, tuple) else out

            stack.callback(m.layers[j].register_forward_hook(put).remove)
        n = 0
        for i in range(0, len(rows), 8):
            batch = rows[i : i + 8]
            ids = torch.nn.utils.rnn.pad_sequence(
                [torch.tensor(z) for z in batch], batch_first=True, padding_value=0
            ).to(m.input_device)
            pos = torch.cat(
                [
                    torch.arange(16, len(z) - 1) + r * ids.size(1)
                    for r, z in enumerate(batch)
                ]
            )
            m.forward(ids)
            for dev in range(torch.cuda.device_count()):
                locs = [k for k, j in enumerate(BLOCKS) if live[j].device.index == dev]
                if not locs:
                    continue
                take = pos.to(torch.device("cuda", dev))
                piece = torch.stack(
                    [live[BLOCKS[k]].flatten(0, 1).index_select(0, take) for k in locs]
                )
                assert torch.isfinite(piece).all()
                bank[locs[0] : locs[-1] + 1, n : n + len(pos)].copy_(piece.cpu())
                del piece
            n += len(pos)
            live.clear()
            if i % 120 == 0:
                print("WIKI SAVED", i, n)
    assert n == total
    return bank, len(rows)


def cluster(bank, dcount):
    router = ActivationRouterCollection(num_clusters=8, projection_dim=64, seed=0)
    info = []
    for l, rows in enumerate(bank):
        j = BLOCKS[l]
        x = rows.cuda()
        router.fit({j: x})
        counts = torch.bincount(
            router.layer_routers_L_dict[j].assign(x), minlength=8
        ).tolist()
        assert min(counts) > 0
        info.append(counts)
        print("ROUTER", j, counts)
        del x
    router.save(str(DIR / "router.temp"))
    (DIR / "router.temp").replace(DIR / "router.pt")
    save(
        DIR / "wiki.json",
        dict(
            sha=SHA,
            documents=dcount,
            positions=bank.size(1),
            counts=info,
            num_clusters=8,
            dimensions=64,
        ),
    )


@torch.no_grad()
def main():
    from edge import load_qwen
    from reader import Capture
    from stock import staged_to

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    assert torch.cuda.device_count() in (2, 4)
    run = load_qwen()
    assert run.blocks == BLOCKS and run.model._logit_softcap is None
    m = run.model
    meta = prepare(m)
    sig = signature(
        HERE / "qwen_bank.py",
        HERE / "representation.py",
        HERE / "train.py",
        DIR / "manifest.json",
    )
    mask = torch.tensor(meta["mask"], device=run.device)
    cache = CACHE / sig
    folder = DIR / "fit"
    folder.mkdir(exist_ok=True, parents=True)
    tic = time.monotonic()
    with staged_dispatch(), patch.object(torch.Tensor, "to", staged_to):
        for split in ("dev", "test"):
            for i, case in enumerate(meta[split]):
                isfit = split == "dev"
                path = folder / f"{i:03d}.npz" if isfit else cache / f"{i:03d}.pt"
                if path.is_file():
                    if isfit:
                        with np.load(path) as z:
                            assert z["signature"].item() == sig
                    continue
                ids = torch.tensor([case["ids"]], device=m.input_device)
                h, c, d, ck, strength = q_features(
                    m, ids, Capture(m, list(range(63)), BLOCKS), BLOCKS
                )
                assert h.shape == (63, 5120) and c.shape == d.shape == (15, 24, 5120)
                if isfit:
                    hs = h.to(run.device).float()
                    A = representations(
                        hs[BLOCKS], c.to(run.device), d.to(run.device), run.bank[BLOCKS]
                    )
                    A["mapped_state"] = (
                        hs[:, None] @ run.bank.transpose(1, 2)
                    ).squeeze(1)
                    A["native_state"] = hs
                    ranks = {
                        k: decode(m, mask, v, case["labels"]).cpu().numpy()
                        for k, v in A.items()
                    }
                    commit(
                        path,
                        signature=sig,
                        index=i,
                        item=case["item"],
                        task=case["task"],
                        targets=list(case["labels"]),
                        min_cos=ck.numpy(),
                        state=h.float().numpy(),
                        strength=strength.numpy(),
                        impact=A["mapped_pair"][:, :, 0].norm(dim=-1).cpu().numpy(),
                        **ranks,
                    )
                    del A
                else:
                    # No evaluation labels or vocabulary projections are used for the held-out cache.
                    save(
                        path,
                        dict(
                            index=i,
                            signature=sig,
                            ids=case["ids"],
                            state=h,
                            att=c,
                            mlp=d,
                            min_cos=ck,
                            strength=strength,
                        ),
                    )
                if i in (0, 1) or (i + 1) % 25 == 0 or i + 1 == len(meta[split]):
                    print(
                        "SAVED",
                        split,
                        i + 1,
                        ck.tolist(),
                        round(time.monotonic() - tic, 1),
                    )
        save(DIR / "cache.json", dict(signature=sig, positions=len(meta["test"])))
        bank, docs = qwiki(m)
    del m, run
    gc.collect()
    torch.cuda.empty_cache()
    cluster(bank, docs)
    print(
        "COMPLETE",
        [
            torch.cuda.max_memory_allocated(j) / 1e9
            for j in range(torch.cuda.device_count())
        ],
    )


if __name__ == "__main__":
    main()
