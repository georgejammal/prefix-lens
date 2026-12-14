"""Decode a fixed bank of KV pairs. Only the final scoring pass accesses target IDs."""

import hashlib, json, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoConfig
from safetensors import safe_open
from huggingface_hub import hf_hub_download
from experiment import ROOT, Run, REVS, LENSES, local_checkpoint
from reader import Capture, rms
from geometry import BUDGET, COLUMNS, draw, bank
import run as scoring
from jpp_eval import native_logits

HERE = Path(__file__).resolve().parent
OUT = ROOT / "results" / HERE.name
OLD = ROOT / "results/kv-block-v1"
CHUNK = 256


def load_pt(path):
    return torch.load(path, weights_only=True, map_location="cpu", mmap=True)


def qwen():
    """Replay only Qwen's 15 fitted softmax attention blocks on archived inputs."""
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5Attention,
        Qwen3_5TextRotaryEmbedding,
        Qwen3_5RMSNorm,
        apply_rotary_pos_emb,
    )

    folder = ROOT / "hf/hub/models--Qwen--Qwen3.6-27B/snapshots" / REVS["qwen"]
    hub, file, rev = LENSES["qwen"]
    local, _ = local_checkpoint(
        folder, hf_hub_download(hub, file, revision=rev, local_files_only=True)
    )
    folder = Path(local)
    cfg = AutoConfig.from_pretrained(str(folder), local_files_only=True).text_config
    cfg._attn_implementation = "eager"
    index = json.loads((folder / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]

    def read(key):
        with safe_open(str(folder / index[key]), framework="pt", device="cpu") as fh:
            return fh.get_tensor(key).to("cuda", torch.bfloat16)

    model, maps, mask = scoring.params()
    print("DECODER READY", flush=True)
    rot = Qwen3_5TextRotaryEmbedding(config=cfg).cuda()
    layers = {}
    for l, typ in enumerate(cfg.layer_types[:-1]):
        if typ == "linear_attention":
            continue
        prefix = f"model.language_model.layers.{l}."
        with torch.device("meta"):
            att = Qwen3_5Attention(cfg, l)
            norm = Qwen3_5RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        att.load_state_dict(
            {k: read(prefix + "self_attn." + k) for k in att.state_dict()}, assign=True
        )
        norm.load_state_dict(
            {"weight": read(prefix + "input_layernorm.weight")}, assign=True
        )
        layers[l] = (att.eval(), norm.eval())
    blocks = list(layers)
    assert blocks == list(range(3, 63, 4))
    return SimpleNamespace(
        model=model,
        rot=rot,
        rotate=apply_rotary_pos_emb,
        blocks=blocks,
        layers=layers,
        maps=maps,
        mask=mask,
        n=63,
        kind="qwen",
    )


def qwen_states(run, idx, raw):
    archive = load_pt(
        scoring.STORE / "route-search-v2/native/qwen/test" / f"{idx:03d}.pt"
    )
    assert archive["revision"] == REVS["qwen"] and archive["ids"] == raw["ids"]
    assert archive["layers"][:15] == run.blocks and raw["layers"] == list(range(63))
    h = torch.cat([raw["past"], raw["current"][:, None]], dim=1).to(
        "cuda", torch.bfloat16
    )
    T = h.size(1)
    angles = run.rot(h[0:1], torch.arange(T, device=h.device)[None])
    qs, ks, vs, gates, outs = [], [], [], [], []
    for j in run.blocks:
        a, norm = run.layers[j]
        inp = norm(h[j - 1 : j])
        d = a.head_dim
        q, g = a.q_proj(inp).view(1, T, -1, 2 * d).chunk(2, -1)
        q = a.q_norm(q)
        k = a.k_norm(a.k_proj(inp).view(1, T, -1, d))
        q, k = run.rotate(q.transpose(1, 2), k.transpose(1, 2), *angles)
        qs.append(q[0, :, -1])
        ks.append(k[0].transpose(0, 1))
        vs.append(a.v_proj(inp).view(T, -1, d))
        gates.append(g[0, -1].sigmoid())
        outs.append(a.o_proj)
    return SimpleNamespace(
        current=h[:, -1].contiguous(),
        q=torch.stack(qs),
        k=torch.stack(ks),
        v=torch.stack(vs),
        gate=torch.stack(gates),
        outs=outs,
        groups=a.num_key_value_groups,
        scale=a.scaling,
        writes=archive["write"][:15].cuda().bfloat16(),
        prob=archive["last"][:15].cuda().bfloat16(),
        norm=None,
    )


def olmo_states(run, idx, raw):
    # Use the same prefix prefill and last-token cached decode as the reference.
    ids = torch.tensor([raw["ids"]], device=run.model.input_device)
    T = ids.size(1)
    cache = run.forward(ids[:, :-1]).past_key_values
    with Capture(run.model, run.blocks, run.blocks).hooks() as cap:
        result = run.forward(ids[:, -1:], cache)
    assert result.past_key_values is not None and run.blocks == list(range(31))
    qs, ks, vs, outs, scales, probs = [], [], [], [], [], []
    for j in run.blocks:
        block = run.model.layers[j]
        a = block.self_attn
        q, k, v = cap.qkv[j]
        assert k.size(1) == T and v.size(1) == T
        groups = a.num_key_value_groups
        logits = (q.reshape(k.size(0), groups, -1) @ k.transpose(1, 2)) * a.scaling
        probs.append(logits.reshape(q.size(0), T).float().softmax(-1).to(v.dtype))
        qs.append(q[:, 0])
        ks.append(k.transpose(0, 1))
        vs.append(v.transpose(0, 1))
        outs.append(a.o_proj)
        norm = block.post_attention_layernorm
        factor = (cap.raw[j].float().square().mean() + norm.variance_epsilon).rsqrt()
        scales.append((factor, norm.weight.float()))
    return SimpleNamespace(
        current=torch.cat([cap.states[j] for j in run.blocks]),
        q=torch.stack(qs),
        k=torch.stack(ks),
        v=torch.stack(vs),
        gate=None,
        outs=outs,
        groups=groups,
        scale=a.scaling,
        writes=torch.stack([cap.writes(j, np.arange(T), T) for j in run.blocks]),
        prob=torch.stack(probs),
        norm=scales,
    )


def weights(rec):
    # Matrix of every current query layer against every key layer.
    # Each softmax is across token positions within ONE key layer.
    L, T, Hk, D = rec.k.shape
    H = rec.q.shape[1]
    assert H == Hk * rec.groups
    q = rec.q.permute(1, 0, 2)
    k = (
        rec.k.repeat_interleave(rec.groups, dim=2)
        .permute(2, 3, 0, 1)
        .reshape(H, D, L * T)
    )
    raw = (q @ k) * rec.scale
    table = (
        raw.reshape(H, L, L, T)
        .float()
        .softmax(-1)
        .to(rec.v.dtype)
        .permute(1, 2, 3, 0)
        .contiguous()
    )
    ix = torch.arange(L, device=q.device)
    err = float((table[ix, ix] - rec.prob.transpose(1, 2)).float().abs().max())
    assert err < 0.04, err
    # Preserve the exact native computation on the diagonal (including BF16 rounding).
    table[ix, ix] = rec.prob.transpose(1, 2)
    return table, err


def projected_write(rec, b, prob, values):
    y = values.repeat_interleave(rec.groups, dim=1)
    if rec.gate is not None:
        y = y * rec.gate[b]
    y = rec.outs[b]((y * prob.unsqueeze(-1)).flatten(1))
    if rec.norm is not None:
        scale, w = rec.norm[b]
        y = (y.float() * scale * w).to(rec.v.dtype)
    return y


def prepare(run, rec, coords):
    """All indices are resolved without labels. A synthetic write uses the query's gate, O and J."""
    table, error = weights(rec)
    blocks = np.asarray(run.blocks)
    n, t = rec.v.shape[:2]
    device = rec.v.device
    current = rec.current.float()
    if run.kind == "qwen":
        z = torch.bmm(current[:, None], run.maps.transpose(1, 2)).squeeze(1)
        maps = run.maps.index_select(0, torch.as_tensor(blocks, device=device))
        # Reproduce the original FP32 transports of earlier writes.
        past = torch.bmm(
            rec.writes[:, :-1].flip(1).float().contiguous(), maps.transpose(1, 2)
        )
        own = torch.bmm(rec.writes[:, -1:].float().contiguous(), maps.transpose(1, 2))
        native = torch.cat([own, past], dim=1)
        del maps
    else:
        joined = [
            torch.cat([current[j : j + 1], rec.writes[b].flip(0).float()])
            @ run.maps[j].T
            for b, j in enumerate(run.blocks)
        ]
        z = torch.stack([u[0] for u in joined])
        native = torch.stack([u[1:] for u in joined])
    z = rms(z)
    # Deduplicate the right vector across all residual layers and all methods.
    unique, rev = np.unique(coords[:, 1:], axis=0, return_inverse=True)
    q, k, v, ak, av = unique.astype(np.int64).T
    loc = np.searchsorted(blocks, np.stack([q, k, v]))
    assert np.array_equal(blocks[loc], np.stack([q, k, v]))
    actual = (q == k) & (q == v) & (ak == av)
    pieces = []
    cos = []
    for b, j in enumerate(run.blocks):
        lo, hi = np.searchsorted(q, [j, j + 1])
        assert hi > lo
        check = projected_write(rec, b, table[b, b], rec.v[b])
        cos.append(
            F.cosine_similarity(
                check.float(), rec.writes[b].float(), dim=-1, eps=1.0e-20
            )
        )
        ki = torch.as_tensor(loc[1, lo:hi], device=device)
        vi = torch.as_tensor(loc[2, lo:hi], device=device)
        pk = torch.as_tensor(t - 1 - ak[lo:hi], device=device)
        pv = torch.as_tensor(t - 1 - av[lo:hi], device=device)
        mixed = projected_write(rec, b, table[b, ki, pk], rec.v[vi, pv])
        u = mixed.float() @ run.maps[j].T
        # Always reuse the archived/native path for the same-layer same-position case.
        mask = torch.as_tensor(actual[lo:hi], device=device)
        u[mask] = native[b, (t - 1 - pk)[mask]]
        pieces.append(rms(u))
    right = torch.cat(pieces)
    checks = torch.stack(cos)
    nonzero = rec.writes.float().norm(dim=-1) > 1e-10
    mincos = float(checks[nonzero].min())
    assert mincos > 0.975 and torch.isfinite(right).all() and torch.isfinite(z).all(), (
        mincos
    )
    left = torch.as_tensor(coords[:, 0].astype(np.int64), device=device)
    index = torch.as_tensor(rev.reshape(-1), device=device)
    return (
        z,
        right,
        left,
        index,
        dict(
            min_cosine=mincos,
            max_prob_error=error,
            right_count=len(unique),
            zero_right=int((right.norm(dim=-1) == 0).sum()),
        ),
    )


def ranks_for_bank(run, inputs, labels):
    # J++'s native BF16 final norm, unembedding and mask; strict greater-than tie rule.
    z, c, left, rev, _ = inputs
    forms = [
        torch.as_tensor(v, device=z.device, dtype=torch.long) for v in labels.values()
    ]
    ranks = []
    bests = []
    for start, end, step in [(0, BUDGET, 100), (BUDGET, len(left), CHUNK)]:
        for a in range(start, end, step):
            b = min(a + step, end)
            pair = 0.5 * z[left[a:b]] + 0.5 * c[rev[a:b]]
            logits = run.model.unembed(pair).index_fill_(1, run.mask, -torch.inf)
            assert logits.dtype == torch.bfloat16
            if a == 0:
                native = native_logits(run.model, pair, run.mask)
                assert torch.equal(logits.float(), native)
            best = torch.stack(
                [logits.index_select(1, f).amax(1) for f in forms], dim=1
            )
            bests.append(best.float())
            ranks.append(
                torch.stack(
                    [
                        1 + (logits > b[:, None]).sum(1, dtype=torch.int32)
                        for b in best.T
                    ],
                    dim=1,
                )
            )
            del logits
    peak = torch.cat(bests).cpu().numpy()
    assert np.isfinite(peak).all()
    return torch.cat(ranks).cpu().numpy(), peak


@torch.inference_mode()
def main(kind, shard, workers):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    assert kind in ("qwen", "olmo") and 0 <= shard < workers
    digest = hashlib.sha256(
        b"".join((HERE / p).read_bytes() for p in ["geometry.py", "engine.py"])
    ).hexdigest()
    cases = json.loads((ROOT / "readout-ablation-v2" / f"{kind}.json").read_text())
    print(
        "LOAD", kind, shard, workers, torch.cuda.get_device_name(), digest, flush=True
    )
    run = qwen() if kind == "qwen" else Run("olmo")
    t0 = time.monotonic()
    print(
        "READY",
        kind,
        run.blocks,
        round(torch.cuda.memory_allocated() / 2**30, 2),
        flush=True,
    )
    for ix in range(shard, len(cases), workers):
        case = cases[ix]
        name = f"{ix:03d}"
        path = OUT / kind / "prompts" / (name + ".npz")
        if path.exists():
            with np.load(path) as f:
                assert str(f["signature"]) == digest and str(f["item"]) == case["item"]
            continue
        raw = load_pt(scoring.STORE / "readout-ablation-v2" / kind / (name + ".pt"))
        assert (
            raw["revision"] == REVS[kind]
            and raw["ids"]
            and len(raw["ids"]) == case["length"]
        )
        assert all(raw[k] == case[k] for k in ("item", "index", "task"))
        arms = draw(run.n, run.blocks, case["length"], ix)
        coords, indices = bank(arms)
        with np.load(OLD / kind / "prompts" / (name + ".npz")) as old:
            assert (
                old["ids"].tolist() == raw["ids"]
                and list(raw["labels"]) == old["targets"].tolist()
            )
            assert (
                str(old["item"]) == case["item"] and str(old["names"][0]) == "isolated"
            )
            assert np.array_equal(old["coords"], arms["native"][:, [0, 1, 4]])
            ref = old["ranks"][0]
        rec = qwen_states(run, ix, raw) if kind == "qwen" else olmo_states(run, ix, raw)
        decoded = prepare(run, rec, coords)
        rank, peaks = ranks_for_bank(run, decoded, raw["labels"])
        diff = (rank[:BUDGET] <= 10) != (ref <= 10)
        scoring.commit(
            path,
            signature=digest,
            index=ix,
            task=case["task"],
            item=case["item"],
            ids=raw["ids"],
            targets=list(raw["labels"]),
            names=list(arms),
            columns=COLUMNS,
            coords=coords,
            indices=indices,
            ranks=rank,
            scores=peaks,
            reference=ref,
            **decoded[-1],
        )
        if ix // workers < 3 or ix // workers % 10 == 9 or ix + workers >= len(cases):
            print(
                "SAVED",
                kind,
                shard,
                ix + 1,
                len(cases),
                "sec",
                round(time.monotonic() - t0, 2),
                "bank",
                len(coords),
                "mincos",
                decoded[-1]["min_cosine"],
                "drift",
                int(diff.sum()),
                "peakGiB",
                round(torch.cuda.max_memory_allocated() / 2**30, 2),
                flush=True,
            )
        del rank, peaks, rec, decoded
    print("COMPLETE", kind, shard, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
