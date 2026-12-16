"""Instruction sensitivity with an identical teacher-forced continuation.
Use the actual attention mask at each copied token. The ablation never edits the instruction.
"""

from contextlib import ExitStack
from engine import torch, read, save, SOURCE, tok_forms, scores, rms, transfer
from span_capture import capture
from lens_evals.eval_utils import resolve_swap_token


def cases():
    d = read(SOURCE / "directed-modulation.json")
    ins = {p["name"]: p["text"] for p in d["phrasings"]}
    for topic in d["topic_categories"]:
        for carrier in d["carrier_sentences"]:
            yield (
                topic,
                carrier,
                {
                    "focus": ins["foc_think"],
                    "suppress": ins["neg_dont"],
                    "mention": ins["men_natural"],
                    "none": "",
                },
            )


def write_span(block, inputs, raw, gate, heads):
    """Vectorize the same earlier-value decomposition over every copied position."""
    q, k, v = inputs
    nh, span, d = q.shape
    length = k.shape[1]
    att = block.self_attn
    assert not getattr(att, "sliding_window", None) or length <= att.sliding_window
    ids = torch.tensor(heads, device=q.device)
    pos = torch.arange(length, device=q.device)
    allow = pos[None, :] <= pos[-span:, None]
    col = ids // att.num_key_value_groups
    weights = (q[ids].float() @ k[col].float().transpose(-2, -1)) * att.scaling
    p = weights.masked_fill(~allow, -torch.inf).softmax(-1)
    past = (
        p.masked_fill(pos[None, :] == pos[-span:, None], 0) @ v[col].float()
    ).transpose(0, 1)
    if gate is not None:
        past = past * gate[:, ids]
    W = att.o_proj.weight.view(-1, nh, d)[:, ids]
    writes = torch.einsum("thd,ohd->tho", past.to(W.dtype), W).float()
    if gate is None:
        norm = block.post_attention_layernorm
        eps = getattr(norm, "variance_epsilon", getattr(norm, "eps", None))
        scale = (
            norm.weight.float() * (raw.float().square().mean(-1, True) + eps).rsqrt()
        )
        if hasattr(block, "layer_scalar"):
            scale = scale * block.layer_scalar.float()
        writes = writes * scale[:, None, :]
    return writes


@torch.no_grad()
def observe(e, ids, span, members, clamps=None):
    current = {}

    def record(j):
        def cb(mod, ins, out):
            x = out if torch.is_tensor(out) else out[0]
            if clamps and j in clamps:
                v = clamps[j]
                x = x.clone()
                t = x[0, -span:].float()
                x[0, -span:] = (t - (t @ v) @ v.T).to(x.dtype)
            current[j] = x[0, -span:]
            return x if torch.is_tensor(out) else (x, *out[1:])

        return cb

    with ExitStack() as stack:
        for j in range(e.n):
            stack.callback(e.m.layers[j].register_forward_hook(record(j)).remove)
        _, qkv, gates, raw = stack.enter_context(capture(e.m, e.groups, span))
        e.m.forward(torch.tensor([ids], device=e.m.input_device))
    J = torch.stack(
        [transfer(current[j], e.device).float() @ e.maps[j].T for j in range(e.n)], 1
    )
    c = torch.empty_like(J)
    for j, picks in e.groups.items():
        slots, heads = zip(*picks)
        z = write_span(e.m.layers[j], qkv[j], raw[j], gates.get(j), heads)
        c[:, list(slots)] = rms(transfer(z, e.device) @ e.maps[j].T)
    z = e.interaction(rms(J[:, e.which]), c)
    return {
        name: torch.cat(
            [scores(e.decode(v), [members]) for v in out.flatten(0, 1).split(128)]
        )
        .reshape(span, e.n)
        .cpu()
        for name, out in [("J++", J), ("Prefix", z)]
    }


def basis(e, words):
    ids = sorted({resolve_swap_token(e.tok, w)[0] for w in words} - {None})
    if not ids:
        return {}
    rows = e.m._lm_head.weight[ids].float()
    first = round(0.25 * (e.n + 1))
    end = round(0.4375 * (e.n + 1))
    return {
        j: transfer(
            torch.linalg.qr((rows @ e.maps[j]).T, mode="reduced")[0],
            next(e.m.layers[j].parameters()).device,
        )
        for j in range(first, end + 1)
    }


def compact(x):
    # Ranks are retained at every readout and every copied token.
    return {k: t.tolist() for k, t in x.items()}


@torch.no_grad()
def run_suppression(e):
    import os, time

    start = time.time()
    folder = e.dest / "suppression"
    for i, (topic, carrier, instructions) in enumerate(cases()):
        if i % int(os.environ.get("SHARDS", 1)) != int(os.environ.get("SHARD", 0)):
            continue
        f = folder / f"{i:04d}.json"
        if f.exists():
            continue
        forms = sorted(
            {x for w in topic["members"] for x in tok_forms(e.tok, w)} - e.exclude
        )
        if not forms:
            save(f, dict(skip="no member ids", topic=topic))
            continue
        real = basis(e, topic["members"])
        # Use the same number of independent directions, and avoid any target or copy word.
        alternatives = "road mail system idea market team company church hotel pencil book radio art wall light roof design website friend train field world news bridge film photo music doctor hospital school phone law chair shop bottle library gift clock".split()
        null = {}
        for w in alternatives:
            v = resolve_swap_token(e.tok, w)[0]
            if v is not None and v not in forms and w not in carrier.lower():
                null[v] = w
        size = next(iter(real.values())).shape[1]
        control = basis(e, list(null.values())[:size])
        assert all(v.shape == control[k].shape for k, v in real.items())
        assert real and control
        row = dict(
            i=i,
            topic=topic,
            carrier=carrier,
            members=forms,
            null_words=list(null.values())[:size],
            layers=sorted(real),
            conditions={},
        )
        copied = None
        for condition, ins in instructions.items():
            prefix = (
                ins.format(x=topic["name"])
                + "\nCopy this sentence exactly: "
                + carrier
                + "\nCopy:\n"
            )
            enc = e.tok(prefix + carrier, return_offsets_mapping=True)
            offsets = enc.offset_mapping
            assert all(a >= len(prefix) or b <= len(prefix) for a, b in offsets)
            n = sum(a >= len(prefix) and b > a for a, b in offsets)
            ids = enc.input_ids
            assert n > 0 and all(a >= len(prefix) and b > a for a, b in offsets[-n:])
            if copied is None:
                copied = ids[-n:]
            assert copied == ids[-n:]
            x = observe(e, ids, n, forms)
            if i == 0:
                # Verify no future information by independently truncating the prompt.
                for end in {1, n}:
                    (a, b), _ = e.readout(ids[: len(ids) - n + end])
                    for key, z in zip(["J++", "Prefix"], [a, b]):
                        t = scores(z, [forms])[:, 0].float().cpu()
                        err = (
                            (torch.log(t) - torch.log(x[key][end - 1].float()))
                            .abs()
                            .mean()
                        )
                        assert err < 0.35, (key, end, err)
                        print("CAUSAL MASK CHECK", key, end, float(err))
            item = {"ids": ids, "clean": compact(x)}
            if condition in ["focus", "suppress"]:
                item["ablate"] = compact(observe(e, ids, n, forms, real))
                item["null"] = compact(observe(e, ids, n, forms, control))
            row["conditions"][condition] = item
        row.update(copied=copied, visible=bool(set(copied) & set(forms)))
        save(f, row)
        if i < 2 or (i + 1) % 20 == 0:
            print("COPIES", i + 1, 440, round(time.time() - start, 1))
