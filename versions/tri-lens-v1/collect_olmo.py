"""Collect frozen, pre-vocabulary features. Never optimize using evaluation prompts."""

from contextlib import ExitStack
from pathlib import Path
import json, time, hashlib
import torch
import torch.nn.functional as F
from common import ROOT, STORE, read, save
from paths import initialize
from screen import load_maps
from representation import signature, rms
from reader import Capture
from lens_evals.eval_utils import (
    candidate_token_ids,
    ORDER_OPS_SYNONYMS,
    all_non_semantic_token_ids,
)

HERE = Path(__file__).resolve().parent
OUT = ROOT / "results" / HERE.name / "olmo"
CACHE = STORE.parent / HERE.name / "olmo"
SOURCE = ROOT / "arith-route-v1"
META = ROOT / "results/context-components-v1/olmo/manifest.json"
PL = ROOT / "results/concept-routing-v1/plan.json"
WIKI = ROOT / "artifacts/prompts.json"
SHA = "8dc1795b2656e4a25f868ab48ba7ba3c71d51f8f616280448440813e88797ac3"


def load(p):
    return json.loads(p.read_text())


def build_data(m):
    raw = load(META)
    tok = m.tokenizer
    sets = {k: raw[k] for k in ["dev", "test"]}
    synthetic = load(HERE / "same.json")
    for split in ("fit", "same_fit", "official", "contrast", "same_test"):
        rows = (
            synthetic[split] if split in synthetic else load(SOURCE / f"{split}.json")
        )
        out = []
        for i, row in enumerate(rows):
            y = row["gold"] if "gold" in row else row["intermediates"][0]
            foil = row["foil"]
            ids = m.encode(row["prompt"])[0].tolist()
            task = row.get("task", "arithmetic")

            def token(t):
                if task == "arithmetic":
                    v = tok(t, add_special_tokens=False).input_ids
                    assert len(v) == 1, t
                    return v
                return candidate_token_ids(tok, t)

            labels = dict(y=token(y), foil=token(foil))
            if split == "official":
                for tag, value in [("accepted", y), ("alt", foil)]:
                    labels[tag] = candidate_token_ids(
                        tok, value, expand_order_ops_synonyms=True
                    )
            assert all(labels.values()) and not set(labels["y"]) & set(labels["foil"])
            if split != "official":
                assert not (set(labels["y"] + labels["foil"]) & set(ids)), (
                    row,
                    labels,
                    ids,
                )
            out.append(
                dict(
                    index=i,
                    item=row["name"],
                    task=task,
                    ids=ids,
                    labels=labels,
                    gold=y,
                    foil=foil,
                    answer=row.get("answer", row.get("target")),
                )
            )
        sets[split] = out
    for k in ("same_fit", "same_test"):
        for a, b in zip(sets[k][::2], sets[k][1::2], strict=True):
            assert (
                a["answer"] == b["answer"]
                and a["gold"] == b["foil"]
                and a["foil"] == b["gold"]
            )
    train = {tuple(r["ids"]) for k in ("dev", "fit", "same_fit") for r in sets[k]}
    assert not any(
        tuple(r["ids"]) in train
        for k in ("test", "contrast", "same_test", "official")
        for r in sets[k]
    )
    spare = {
        i
        for s in ORDER_OPS_SYNONYMS
        for i in candidate_token_ids(tok, s, expand_order_ops_synonyms=True)
    }
    amask = sorted(all_non_semantic_token_ids(tok, m._lm_head.weight.shape[0]) - spare)
    assert len(amask) == 6986
    for rows in sets.values():
        for c in rows:
            mask = set(amask if c["task"] == "arithmetic" else raw["mask"])
            assert all(set(v) - mask for v in c["labels"].values()), c
    return dict(
        sets=sets,
        mask=raw["mask"],
        amask=amask,
        heads=load(PL)["fixed_heads"]["fixed_mix"],
    )


def groups(heads):
    return {
        j: [(k, h) for k, (l, h) in enumerate(heads) if j == l]
        for j in sorted(set(l for l, h in heads))
    }


def mean_bank(m, heads):
    # Compute means for the exact token IDs seen in WikiText only. Include BOS, exclude padding.
    rows = m.tokenizer(
        load(WIKI), max_length=128, truncation=True, add_special_tokens=True
    ).input_ids
    assert len(rows) == 1000
    device = m.input_device
    hist = torch.bincount(
        torch.tensor([v for r in rows for v in r]), minlength=m._lm_head.weight.size(0)
    )
    lookup = (hist > 0).long().cumsum(0) * (hist > 0).long()
    lookup = lookup.to(device)
    lookup_heads = groups(heads)
    bank = torch.zeros(int(lookup.max()) + 1, 64, 128, device=device)
    live = {}
    with ExitStack() as stack:
        for j, grp in lookup_heads.items():
            hh = torch.tensor([h for k, h in grp], device=device)

            def record(mod, inp, out, j=j, hh=hh):
                live[j] = out.reshape(-1, 32, 128).index_select(1, hh)

            stack.callback(
                m.layers[j].self_attn.v_proj.register_forward_hook(record).remove
            )
        inverse = torch.tensor(
            [k for grp in lookup_heads.values() for k, h in grp], device=device
        ).argsort()
        for i in range(0, len(rows), 8):
            batch = rows[i : i + 8]
            ids = torch.nn.utils.rnn.pad_sequence(
                [torch.tensor(r) for r in batch], batch_first=True, padding_value=0
            ).to(device)
            valid = torch.cat(
                [
                    torch.arange(len(row)) + n * ids.size(1)
                    for n, row in enumerate(batch)
                ]
            ).to(device)
            m.forward(ids)
            val = (
                torch.cat(list(live[j] for j in lookup_heads), 1)
                .index_select(1, inverse)
                .index_select(0, valid)
            )
            bank.index_add_(0, lookup[ids.flatten()[valid]], val.float())
            live.clear()
            if i % 200 == 0:
                print("WIKI", i)
    bank[1:] /= hist[hist > 0].to(device)[:, None, None]
    assert torch.isfinite(bank).all() and bank[0].abs().max() == 0
    return dict(mean=bank.cpu(), lookup=lookup.cpu(), hist=hist, documents=len(rows))


def feature(m, M, ids, lookup, means, head_groups):
    L = len(M)
    with Capture(m, list(range(L)), list(head_groups)).hooks() as cap:
        m.forward(ids)
    h = torch.cat([cap.states[j] for j in range(L)]).float()
    z = (h[:, None] @ M.transpose(1, 2)).squeeze(1)
    out = torch.empty(2, 64, h.size(1), device=h.device)
    keys = lookup[ids[0, :-1]]
    mu = means.index_select(0, keys)
    checks = []
    for j, group in head_groups.items():
        kidx = [k for k, hid in group]
        heads = [hid for k, hid in group]
        b = m.layers[j]
        q, k, v = cap.qkv[j]
        assert q.shape[0] == k.shape[0] == 32 and v.shape[1] == ids.size(1)
        assert not b.self_attn.sliding_window or b.self_attn.sliding_window >= ids.size(
            1
        )
        prob = (
            (q.float() @ k.float().transpose(-2, -1)) * b.self_attn.scaling
        ).softmax(-1)
        full = (prob @ v.float()).squeeze(1)
        past = (prob[:, :, :-1] @ v[:, :-1].float()).squeeze(1)
        centered = past.clone()
        # Linearity lets us subtract the weighted mean values after pooling.
        # The same attention weights apply to both terms. Unknown IDs use row zero.
        centered[heads] -= (prob[heads, :, :-1] @ mu[:, kidx].transpose(0, 1)).squeeze(
            1
        )
        writes = torch.einsum(
            "xhd,ohd->xho",
            torch.stack((full, past, centered)).to(v.dtype),
            b.self_attn.o_proj.weight.view(-1, 32, 128),
        ).float()
        raw = cap.raw[j].float()
        checks.append(F.cosine_similarity(writes[0].sum(0), raw, dim=0))
        norm = b.post_attention_layernorm
        scale = (
            norm.weight.float() * (raw.square().mean() + norm.variance_epsilon).rsqrt()
        )
        out[:, kidx] = rms((writes[1:, heads] * scale) @ M[j].T)
    check = torch.stack(checks).min()
    assert check > 0.98 and torch.isfinite(out).all()
    return z, out, check, (keys > 0).sum()


@torch.no_grad()
def main():
    t = time.monotonic()
    assert hashlib.sha256(WIKI.read_bytes()).hexdigest() == SHA
    sig = signature(
        HERE / "collect_olmo.py",
        HERE / "same.json",
        META,
        PL,
        WIKI,
        *[SOURCE / (n + ".json") for n in ["fit", "contrast", "official"]],
    )
    folder = CACHE / sig
    OUT.mkdir(parents=True, exist_ok=True)
    print("START", sig)
    m = initialize()
    manifest = build_data(m)
    print(
        "COHORT", {k: len(v) for k, v in manifest["sets"].items()}, time.monotonic() - t
    )
    M = load_maps("olmo")
    heads = manifest["heads"]
    assert len(heads) == 64
    hg = groups(heads)
    path = folder / "means.pt"
    if not path.exists():
        data = mean_bank(m, heads)
        save(path, data)
    else:
        data = read(path)
    lookup = data["lookup"].cuda()
    means = data["mean"].cuda()
    manifest.update(
        signature=sig, wiki_tokens=int(data["hist"].sum()), types=len(means) - 1
    )
    del data
    save(OUT / "manifest.json", manifest)
    print("MEANS", means.shape, time.monotonic() - t)
    for split in [
        "dev",
        "fit",
        "same_fit",
        "test",
        "official",
        "contrast",
        "same_test",
    ]:
        cases = manifest["sets"][split]
        for i in range(0, len(cases), 16):
            path = folder / f"{split}-{i:03d}.pt"
            if path.exists():
                continue
            batch = cases[i : i + 16]
            tuples = [
                feature(
                    m,
                    M,
                    torch.tensor([c["ids"]], device=m.input_device),
                    lookup,
                    means,
                    hg,
                )
                for c in batch
            ]
            z, x, ck, hits = [torch.stack(col).cpu() for col in zip(*tuples)]
            save(
                path,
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
            if i % 64 == 0 or i + 16 >= len(cases):
                print(
                    "SAVED",
                    split,
                    i + len(batch),
                    float(ck.min()),
                    round(time.monotonic() - t, 1),
                )
    save(
        OUT / "complete.json",
        dict(signature=sig, peak_gb=torch.cuda.max_memory_allocated() / 1e9),
    )
    print("COMPLETE")


if __name__ == "__main__":
    main()
