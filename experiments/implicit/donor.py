"""Counterfactual head intervention on reciprocal geography prompts.
Neither the answer direction nor a learned vocabulary vector is injected into the model.
"""

import time, random
from contextlib import ExitStack
from engine import torch, tok_forms, scores, SOURCE, read, save, transfer
from swaps import facts


def clean(e, row):
    ids = e.encode(row["prompt"])
    a = tok_forms(e.tok, row["answer"])
    b = tok_forms(e.tok, row["swap_answer"])
    concepts = tok_forms(e.tok, row["intermediate"])
    if not a or not b or set(a) & set(b) or not concepts:
        return
    (_, z), last = e.readout(ids, retain=True)
    predicted = facts(e.m.unembed(last[None]), a, b, e.format)[0]
    if predicted["original"] != 1:
        return
    ranks = scores(z, [concepts])[:, 0].tolist()
    past = {}
    for j, (w, v, _, _) in e.contrib.items():
        # Weighted sum before output projection. A Qwen gate is already in v.
        past[j] = torch.einsum("ht,htd->hd", w[:, :-1], v[:, :-1])
    return dict(
        ids=ids, ranks=ranks, clean=predicted, origin=a, other=b, past=past, trial=row
    )


def transplant(e, recipient, donor, seed):
    """Add donor-minus-recipient clean writes at t. Preserve self and all other
    heads. Residual, norm and feedforward computations continue normally."""
    rng = random.Random(seed)
    arms = ["frozen", "matched", "hit", "matched_hit", "all_heads"]
    scales = [1.0, 2.0]
    mask = {}
    for j, group in e.groups.items():
        old = recipient["past"][j]
        delta = donor["past"][j] - old
        hs = [k for i, k in group]
        hit = [k for i, k in group if recipient["ranks"][i] <= 10]
        H = old.shape[0]
        random_heads = rng.sample(range(H), len(hs))
        x = torch.zeros(len(arms), H, 1, device=old.device)
        x[0, hs] = 1
        x[1, random_heads] = 1
        x[2, hit] = 1
        x[3, random_heads[: len(hit)]] = 1
        x[4] = 1
        mask[j] = (x * delta)[None].expand(len(scales), -1, -1, -1).clone()
        mask[j][1] *= 2
    with ExitStack() as stack:
        for j, delta in mask.items():

            def hook(module, args, delta=delta):
                x = args[0].clone()
                # Row zero is the unedited control in exactly the same batch.
                x[1:, -1] = (x[1:, -1].float() + delta.flatten(0, 1).flatten(1)).to(
                    x.dtype
                )
                return (x, *args[1:])

            stack.callback(
                e.m.layers[j].self_attn.o_proj.register_forward_pre_hook(hook).remove
            )
        last = []

        def store(mod, inps, y):
            last.append((y if torch.is_tensor(y) else y[0])[:, -1])

        stack.callback(e.m.layers[-1].register_forward_hook(store).remove)
        ids = torch.tensor(
            [recipient["ids"]] * (1 + len(arms) * len(scales)), device=e.m.input_device
        )
        e.m.forward(ids)
        stats = facts(
            e.m.unembed(transfer(last[0], e.device)),
            recipient["origin"],
            recipient["other"],
            e.format,
        )
    return dict(
        name=recipient["trial"]["name"],
        peer=donor["trial"]["name"],
        clean=recipient["clean"],
        heads=len(e.order),
        hits=sum(x <= 10 for x in recipient["ranks"]),
        sham=stats[0],
        edits={
            arm: {str(s): stats[1 + i * len(arms) + j] for i, s in enumerate(scales)}
            for j, arm in enumerate(arms)
        },
    )


@torch.no_grad()
def run_donor(e):
    trials = {r["name"]: r for r in read(SOURCE / "hops.json") if r.get("peer")}
    todo = [x for x in trials.values() if x["name"] < x["peer"]]
    count = 0
    start = time.time()
    for i, x in enumerate(todo):
        path = e.dest / "donor" / f"{i:04d}.json"
        if path.exists():
            count += int("edits" in read(path))
            continue
        y = trials[x["peer"]]
        assert y["swap_answer"] == x["answer"] and y["peer"] == x["name"]
        a = clean(e, x)
        b = clean(e, y) if a else None
        if a and b:
            out = [transplant(e, a, b, 3 * i + 1), transplant(e, b, a, 3 * i + 1)]
            count += 1
            save(path, dict(edits=out))
        else:
            save(
                path,
                dict(
                    skip="both prompts must be clean and scoreable",
                    pair=[x["name"], y["name"]],
                ),
            )
        if i % 25 == 0:
            print("DONOR", i + 1, len(todo), count, round(time.time() - start, 1))
    print("DONOR FINISHED", count, len(todo))

    from distractor import run_double

    run_double(e)
