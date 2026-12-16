"""Collect exact final-row attention probabilities and frozen concept logits.
The two evaluation labels never enter a model forward. Equal-length batches have
no padding. The event-only condition has no question in its input.
"""

import json, time, os, sys, contextlib, hashlib
import numpy as np
from collections import defaultdict
from pathlib import Path
from copy import copy
from contextlib import ExitStack
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from engine import Engine, torch, staged_dispatch, transfer, rms, save, tok_forms
from volta import setup

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ["ROLE_OUT"])


def encode(e, r, stage):
    text = r["event"] + ([""] + r["questions"])[stage]
    ids = e.encode(text)
    tokens = e.tok.convert_ids_to_tokens(ids)
    # Tokenize through a boundary rather than matching isolated token strings.
    spans = []
    for city in r["cities"]:
        start = text.index(" " + city)
        l = e.encode(text[:start])
        u = e.encode(text[: start + 1 + len(city)])
        assert ids[: len(l)] == l and ids[: len(u)] == u and len(u) > len(l)
        spans.append([len(l), len(u)])
    groups = [sorted(set(tok_forms(e.tok, n)) - e.exclude) for n in r["names"]]
    assert all(groups) and not set(groups[0]) & set(groups[1]), (r["names"], groups)
    assert not set(ids) & set(groups[0] + groups[1]), (text, groups)
    return dict(
        i=r["id"], stage=stage, ids=ids, tokens=tokens, spans=spans, groups=groups
    )


@contextlib.contextmanager
def monitor(e, layers):
    # The original attention function is untouched. Copy Q, K, V of the requested rows.
    qkv = {}
    raw = {}
    states = {}
    gates = {}
    tag = "role_capture"
    sdpa = ALL_ATTENTION_FUNCTIONS["sdpa"]

    def observe(mod, q, k, v, *args, **kwargs):
        qkv[mod.layer_idx] = (q[:, :, -1:], k, v)
        return sdpa(mod, q, k, v, *args, **kwargs)

    with ExitStack() as st:
        ALL_ATTENTION_FUNCTIONS[tag] = observe
        st.callback(ALL_ATTENTION_FUNCTIONS.__delitem__, tag)

        def hook(j):
            def rec(mod, ins, out):
                states[j] = (out if torch.is_tensor(out) else out[0])[:, -1].clone()

            return rec

        for j, l in enumerate(e.m.layers):
            st.callback(l.register_forward_hook(hook(j)).remove)
            if j not in layers:
                continue
            a = l.self_attn
            assert a.config._attn_implementation == "sdpa"
            st.callback(setattr, a, "config", a.config)
            a.config = copy(a.config)
            a.config._attn_implementation = tag

            def post(mod, ins, out, j=j):
                raw[j] = out[:, -1].clone()

            st.callback(a.o_proj.register_forward_hook(post).remove)
            if a.q_proj.out_features != a.o_proj.in_features:

                def gate(mod, ins, out, j=j):
                    D = mod.out_features // 2
                    d = e.m.layers[j].self_attn.head_dim
                    gates[j] = (
                        out[:, -1].view(len(out), D // d, 2 * d)[:, :, d:].sigmoid()
                    )

                st.callback(a.q_proj.register_forward_hook(gate).remove)
        yield qkv, raw, states, gates


def stats(e, z, groups, full):
    # Compare the two countries within the same vocabulary readout.
    B, N, D = z.shape
    flat = z.reshape(-1, D)
    if full:
        # Compute exact best rank over accepted token forms and top ten recall.
        score = []
        rank = []
        for begin in range(0, B, 2):
            v = e.decode(z[begin : begin + 2].flatten(0, 1)).reshape(
                -1, N, e.m._lm_head.weight.size(0)
            )
            for k, vs in enumerate(v):
                best = torch.stack(
                    [vs[:, ix].max(-1).values for ix in groups[begin + k]], 1
                )
                score.append(best.float())
                rank.append(
                    torch.stack(
                        [
                            1 + (vs > best[:, a : a + 1]).sum(1, dtype=torch.int32)
                            for a in range(2)
                        ],
                        1,
                    )
                )
            del vs, v
        return torch.stack(score), torch.stack(rank)
    ids = sorted({i for pair in groups for g in pair for i in g})
    w = e.m._lm_head.weight
    logits = torch.nn.functional.linear(
        e.m._final_norm(flat.to(w.dtype)), w[ids]
    ).reshape(B, N, -1)
    if e.m._logit_softcap is not None:
        cap = e.m._logit_softcap
        logits = cap * torch.tanh(logits / cap)
    return torch.stack(
        [
            torch.stack(
                [logits[b, :, [ids.index(i) for i in g]].amax(1) for g in pair], 1
            )
            for b, pair in enumerate(groups)
        ]
    ).float(), None


@torch.inference_mode()
def measure(e, rows, layers):
    stage = rows[0]["stage"]
    B = len(rows)
    L = len(rows[0]["ids"])
    ids = torch.tensor([r["ids"] for r in rows], device=e.m.input_device)
    with monitor(e, layers) as (qkv, raw, states, gates):
        e.m.forward(ids)
    assert set(qkv) == set(layers)
    result = {}
    masks = ids.new_zeros((B, 2, L), dtype=torch.float32)
    for i, r in enumerate(rows):
        for p, (a, b) in enumerate(r["spans"]):
            masks[i, p, a:b] = 1
    mass = []
    cos = []
    examples = []
    index = []
    J = []
    c = torch.empty(B, e.n, e.m.d_model, device=e.device)
    if not stage:
        for j in range(e.n):
            J.append(transfer(states[j], e.device).float() @ e.maps[j].T)
    for j in layers:
        block = e.m.layers[j]
        a = block.self_attn
        q, k, v = qkv[j]
        _, H, _, D = q.shape
        assert not getattr(a, "sliding_window", None) or a.sliding_window >= L
        k, v = [t.repeat_interleave(a.num_key_value_groups, 1) for t in (k, v)]
        assert tuple(k.shape) == (B, H, L, D)
        att = (
            (q.float() @ k.float().transpose(-2, -1) * a.scaling).softmax(-1).squeeze(2)
        )
        mass.append(
            transfer(att @ transfer(masks, att.device).transpose(1, 2), e.device)
        )
        index.extend([[j, h] for h in range(H)])
        keep = [i for i, r in enumerate(rows) if 224 <= r["i"] < 232]
        if keep:
            examples.append(transfer(att[keep], e.device))
        v = v.float()
        if j in gates:
            v = v * gates[j][:, :, None, :].float()
        W = a.o_proj.weight
        full = (att[:, :, None, :] @ v).squeeze(2).reshape(B, -1)
        ref = torch.nn.functional.linear(full.to(W.dtype), W).float()
        cos.append(
            transfer(
                torch.nn.functional.cosine_similarity(ref, raw[j].float(), dim=-1),
                e.device,
            )
        )
        if not stage and j in e.groups:
            slots, heads = zip(*e.groups[j])
            past = (att[:, heads, None, :-1] @ v[:, heads, :-1, :]).squeeze(2)
            write = torch.einsum(
                "bhd,nhd->bhn", past.to(W.dtype), W.view(-1, H, D)[:, heads, :]
            ).float()
            if j not in gates:
                norm = block.post_attention_layernorm
                eps = getattr(norm, "variance_epsilon", getattr(norm, "eps", None))
                scale = (
                    norm.weight.float()
                    * (raw[j].float().square().mean(-1, keepdim=True) + eps).rsqrt()
                )
                if hasattr(block, "layer_scalar"):
                    scale = scale * block.layer_scalar.float()
                write = write * scale[:, None, :]
            c[:, list(slots)] = rms(transfer(write, e.device) @ e.maps[j].T)
    mincos = torch.stack(cos, 1).amin(1)
    assert mincos.min() > 0.98, mincos
    result.update(mass=torch.cat(mass, 1), check=mincos)
    if examples:
        result["example"] = torch.cat(examples, 1)
    groups = [r["groups"] for r in rows]
    final = transfer(states[e.n], e.device).float()[:, None, :]
    result["answer"], result["finalrank"] = stats(e, final, groups, True)
    if not stage:
        J = torch.stack(J, dim=1)
        h = rms(J[:, e.which])
        z = e.interaction(h, c)
        for key, u in [("jpp", J), ("avg", (h + c) * 0.5), ("prefix", z)]:
            result[key], rank = stats(e, u, groups, key != "avg")
            if rank is not None:
                result[key + "rank"] = rank
        # Additional same-position control. Replace attention by prefix-unrelated state
        # by using the identical mapped h in both input slots of the frozen interaction.
        result["duplicate"], _ = stats(e, e.interaction(h, h), groups, False)
    return {k: t.cpu().numpy() for k, t in result.items()}, index


def run(kind, group="main"):
    setup()
    e = Engine(kind)
    dest = OUT / kind
    dest.mkdir(parents=True, exist_ok=True)
    source = HERE / ("prompts.json" if group == "main" else "transfer-prompts.json")
    events = json.loads(source.read_text())
    layers = [
        i for i, l in enumerate(e.m.layers) if getattr(l, "self_attn", None) is not None
    ]
    assert set(e.groups) <= set(layers)
    batch = defaultdict(list)
    for stage in range(3):
        for ev in events:
            t = encode(e, ev, stage)
            batch[stage, len(t["ids"])].append(t)
    save(dest / "inputs.json", [r for rows in batch.values() for r in rows])
    start = time.time()
    n = 0
    with staged_dispatch():
        for (stage, L), rs in sorted(batch.items()):
            for i in range(0, len(rs), 12):
                rows = rs[i : i + 12]
                target = dest / f"{stage}-{L}-{i:04d}.npz"
                n += len(rows)
                if target.exists():
                    continue
                r, heads = measure(e, rows, layers)
                if not (dest / "meta.json").exists():
                    save(
                        dest / "meta.json",
                        dict(
                            kind=kind,
                            heads=heads,
                            selected=e.order,
                            maps=e.n,
                            torch=torch.__version__,
                            gpu=torch.cuda.get_device_name(),
                            prompt_sha=hashlib.sha256(source.read_bytes()).hexdigest(),
                        ),
                    )
                with target.with_suffix(".tmp").open("wb") as stream:
                    np.savez_compressed(stream, ids=[v["i"] for v in rows], **r)
                target.with_suffix(".tmp").replace(target)
                if i % 120 == 0:
                    print(
                        "MEASURE",
                        kind,
                        stage,
                        n,
                        len(events) * 3,
                        "cos",
                        r["check"].min(),
                        "seconds",
                        round(time.time() - start, 1),
                    )
    print("DONE", kind, n, "elapsed", time.time() - start)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=["olmo", "qwen", "gemma"])
    p.add_argument("--group", choices=["main", "transfer"], default="main")
    args = p.parse_args()
    run(args.model, args.group)
