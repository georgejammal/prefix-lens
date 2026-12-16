"""Counterfactuals before the question is visible.

All runs in a pair share exactly the same event description. The perturbation
is computed on this description, saved, and reused for both questions.
No token of either question is touched. No label chooses a head.
"""

import os, time, random
from contextlib import ExitStack
from engine import torch, SOURCE, save, read, scores, transfer, tok_forms
from span_capture import capture


def past_writes(e, ids, span):
    """[event tokens, heads, head dimension] with the self value removed."""
    with capture(e.m, e.groups, span) as (_, qkv, gates, raw):
        e.m.forward(torch.tensor([ids], device=e.m.input_device))
    result = {}
    for j, (q, k, v) in qkv.items():
        a = e.m.layers[j].self_attn
        H, T, D = q.shape
        assert T == span and k.size(1) == len(ids)
        assert not getattr(a, "sliding_window", None) or len(ids) <= a.sliding_window
        k, v = [x.repeat_interleave(a.num_key_value_groups, 0).float() for x in (k, v)]
        pos = torch.arange(len(ids), device=q.device)
        offset = pos[None, :] - pos[-span:, None]
        s = (q.float() @ k.transpose(1, 2)) * a.scaling
        p = s.masked_fill(offset > 0, -torch.inf).softmax(-1)
        past = (p.masked_fill(offset == 0, 0) @ v).transpose(0, 1)
        all_values = (p @ v).transpose(0, 1)
        if j in gates:
            past = past * gates[j]
            all_values = all_values * gates[j]
        y = all_values.flatten(1).to(a.o_proj.weight.dtype) @ a.o_proj.weight.T
        cosine = torch.nn.functional.cosine_similarity(y.float(), raw[j].float(), dim=1)
        assert float(cosine.min()) > 0.98
        result[j] = past
    return result


def plans(e, old, new, seed):
    rng = random.Random(312000 + seed)
    masks = {}
    for j, items in e.groups.items():
        d = new[j] - old[j]
        T, H, D = d.shape
        selected = [k for _, k in items]
        rnd = rng.sample(range(H), len(selected))

        def subset(heads):
            x = torch.zeros_like(d)
            x[:, heads] = d[:, heads]
            return x

        main, rand = subset(selected), subset(rnd)

        def norm(x):
            return x.square().sum((1, 2), keepdim=True).sqrt()

        matching = rand * norm(main) / norm(rand).clamp(min=1e-8)
        masks[j] = torch.stack([main, matching, 2 * main, 2 * matching, d]).flatten(2)
    return masks


NAMES = ["base", "selected", "matched", "selected_x2", "matched_x2", "all_heads"]


def ask(e, ids, where, delta, groups):
    first, last = where
    assert first < last < len(ids)
    with ExitStack() as stack:
        for j, updates in delta.items():
            assert updates.shape[1] == last - first

            def patch(module, args, u=updates):
                x = args[0].clone()
                x[1:, first:last] = (x[1:, first:last].float() + u).to(x.dtype)
                return (x, *args[1:])

            stack.callback(
                e.m.layers[j].self_attn.o_proj.register_forward_pre_hook(patch).remove
            )
        out = []

        def read_last(mod, inp, z):
            out.append((z if torch.is_tensor(z) else z[0])[:, -1])

        stack.callback(e.m.layers[-1].register_forward_hook(read_last).remove)
        e.m.forward(torch.tensor([ids] * len(NAMES), device=e.m.input_device))
        z = e.m.unembed(transfer(out[0], e.device)).float()
    rank = scores(z.index_fill(1, e.format, -torch.inf), groups)
    odds = torch.stack([z[:, ii].logsumexp(1) for ii in groups], 1)
    return {
        name: dict(ranks=r, logmass=v)
        for name, r, v in zip(NAMES, rank.tolist(), odds.tolist(), strict=True)
    }


@torch.no_grad()
def run_roleswap(e):
    t = time.time()
    for i, r in enumerate(read(SOURCE / "roleswap.json")):
        if i % int(os.getenv("SHARDS", 1)) != int(os.getenv("SHARD", 0)):
            continue
        dest = e.dest / "roleswap" / f"{i:04d}.json"
        if dest.exists():
            continue
        groups = [tok_forms(e.tok, r[x]) for x in ["original", "replacement", "shared"]]
        if not all(groups) or len(set(sum(groups, []))) != len(sum(groups, [])):
            save(dest, dict(i=i, skip="unscorable"))
            continue
        a, b = r["left"], r["right"]
        prefixes = [e.encode(text + r["tail"]) for text in (a, b)]
        start = [len(e.encode(text)) for text in (a, b)]
        assert prefixes[0][start[0] :] == prefixes[1][start[1] :]
        length = len(prefixes[0]) - start[0]
        assert length > 1
        old, new = [past_writes(e, x, length) for x in prefixes]
        delta = plans(e, old, new, i)
        runs = []
        for k, context in enumerate([a, b]):
            if k:
                delta = {j: -v for j, v in delta.items()}
            q = []
            for question in r["questions"]:
                ids = e.encode(context + r["tail"] + question)
                assert ids[: len(prefixes[k])] == prefixes[k]
                q.append(ask(e, ids, (start[k], len(prefixes[k])), delta, groups))
            runs.append(q)
        save(
            dest,
            dict(
                i=i,
                span=length,
                changed_role=r["changed_role"],
                groups=groups,
                answers=runs,
            ),
        )
        if i % 12 == 0:
            print("ROLE INTERCHANGE", i + 1, 144, round(time.time() - t, 1))
    print("ROLE END", round(time.time() - t, 1))
    from delegations import run_delegations

    run_delegations(e)
