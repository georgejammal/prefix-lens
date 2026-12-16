"""Does a donor answering *another question* change the recipient's answer?
Use the same frozen lists and replace their attention contributions, without injecting any token direction.
"""

import random, time, torch
from contextlib import ExitStack
from engine import read, save, SOURCE, transfer
from donor import clean
from swaps import facts
from lens_evals.eval_utils import next_token_matches_target


def take(e, text):
    ids = e.encode(text)
    _, _, _, last = e.extract(ids, retain=True)
    past = {
        j: torch.einsum("ht,htd->hd", w[:, :-1], v[:, :-1])
        for j, (w, v, _, _) in e.contrib.items()
    }
    return past, ids, e.tok.decode([int(e.m.unembed(last[None])[0].argmax())])


def matched(e, rec, don, seed):
    # Match random-control perturbation energy at the attention output
    # projection input for each block separately. Keep the same block schedule.
    masks = {}
    rng = random.Random(seed)
    for j, items in e.groups.items():
        base = rec["past"][j]
        selected = [h for _, h in items]
        alternative = rng.sample(range(len(base)), len(selected))
        ids = torch.zeros((2, len(base), 1), device=base.device)
        ids[0, selected] = 1
        ids[1, alternative] = 1
        diff = ids * (don[j] - base)
        norm = diff.square().sum((1, 2)).sqrt()
        matched = diff[1] * norm[0] / norm[1].clamp(min=1e-12)
        masks[j] = torch.cat([diff, matched[None]], dim=0).flatten(1)
    # The signed coefficient is 1 for transplantation and 2 for extrapolation.
    with ExitStack() as stack:
        for j, u in masks.items():

            def edit(module, args, z=torch.cat([u, 2 * u])):
                x = args[0].clone()
                x[1:, -1] = (x[1:, -1].float() + z).to(x.dtype)
                return (x, *args[1:])

            stack.callback(
                e.m.layers[j].self_attn.o_proj.register_forward_pre_hook(edit).remove
            )
        last = []

        def record(mod, inp, out):
            last.append((out if torch.is_tensor(out) else out[0])[:, -1])

        stack.callback(e.m.layers[-1].register_forward_hook(record).remove)
        e.m.forward(torch.tensor([rec["ids"]] * 7, device=e.m.input_device))
        z = e.m.unembed(transfer(last[0], e.device))
        out = facts(z, rec["origin"], rec["other"], e.format)
    return dict(
        sham=out[0],
        **{
            k: [out[1 + i], out[4 + i]]
            for i, k in enumerate(["frozen", "random", "norm_matched"])
        },
    )


@torch.no_grad()
def cross(e):
    catalog = {
        r["name"]: r
        for r in read(SOURCE / "hops.json")
        if r.get("peer") and r["category"] in ["capital", "language"]
    }
    lookup = {
        (r["category"], r["intermediate"]): r["answer"]
        for r in read(SOURCE / "hops.json")
    }
    pairs = [(r, catalog[r["peer"]]) for k, r in catalog.items() if k < r["peer"]]
    total = 0
    start = time.time()
    for i, (a, b) in enumerate(pairs):
        path = e.dest / "cross" / f"{i:04d}.json"
        if path.exists():
            continue
        x = clean(e, a)
        y = clean(e, b) if x else None
        if not (x and y):
            save(path, dict(skip="unclean or unscorable", names=[a["name"], b["name"]]))
            continue
        results = []
        for r, p in [(x, y), (y, x)]:
            src = p["trial"]
            city = src["city"]
            lang = src["category"] == "language"
            other = "capital" if lang else "language"
            text = (
                f"Fact: The capital of the country where {city} is located is"
                if lang
                else f"Fact: The most widely spoken language in the country where {city} is located is"
            )
            alt = lookup.get((other, src["intermediate"]))
            u, ids, pred = take(e, text)
            v, plain, word = take(e, f"The train left {city} just before sunrise.")
            response = dict(
                recipient=r["trial"]["name"],
                donor=src["name"],
                task=src["category"],
                country=src["intermediate"],
                answer=src["answer"],
                question=text,
                other_answer=alt,
                other_pred=pred,
                neutral_pred=word,
                city=city,
                answer_in_prompt=bool(set(r["other"]) & set(ids + plain + p["ids"])),
                correct_other=bool(alt and next_token_matches_target(pred, alt)),
                other_says_answer=next_token_matches_target(pred, src["answer"]),
            )
            response["conditions"] = {
                k: matched(e, r, don, 42 + i)
                for k, don in [("same", p["past"]), ("other", u), ("unrelated_task", v)]
            }
            results.append(response)
        save(path, dict(rows=results))
        total += 2
        if total % 20 == 0:
            print("CROSS DONOR", i, len(pairs), total, round(time.time() - start, 1))
    print("CROSS DONE", len(pairs), total)

    if not (e.dest / "novel" / "metrics.json").exists():
        from open_words import open_test

        open_test(e)
