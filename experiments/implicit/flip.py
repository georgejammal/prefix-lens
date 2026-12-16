"""Can the same two cities exchange roles before the question appears?

Each batch contains two untouched prompts followed by the same two inputs
for each intervention. Activation donors are always the untouched opposite
direction. Autoregressive masking makes the edits blind to the question.
"""

from contextlib import ExitStack
import random, sys, time
from engine import (
    Engine,
    SOURCE,
    torch,
    save,
    read,
    tok_forms,
    scores,
    transfer,
    staged_dispatch,
)

QUESTIONS = {
    "fund": ("providing financial backing", "receiving financial backing"),
    "host": ("welcoming guests", "visiting as guests"),
    "teach": ("giving the lesson", "receiving the lesson"),
    "help": ("giving assistance", "receiving assistance"),
}
CONDITIONS = [
    "base",
    "all_first",
    "order_early",
    "control_early",
    "end_early",
    "order_late",
    "end_late",
    "heads",
    "matched",
]


def make_pairs():
    # One event per country pair. Pick the first of the two randomly drawn verbs.
    rows = read(SOURCE / "voice.json")
    assert len(rows) == 792
    out = []
    for a, b in zip(rows[::12], rows[1::12], strict=True):
        assert a["roles"] == b["roles"][::-1] and a["split"] == b["split"] == "active"
        verb = a["roles"][1]
        queries = [
            " The home country of the delegation " + q + " is" for q in QUESTIONS[verb]
        ]
        out.append(
            dict(
                key=a["pair"],
                group=a["group"],
                text=[a["prompt"], b["prompt"]],
                questions=queries,
                countries=a["roles"][::2],
                verb=verb,
            )
        )
    assert len({p["group"] for p in out}) == len(out) == 66
    return out


def forward(e, ix, start, stop, terms, seed, groups):
    assert len(ix[0]) == len(ix[1]) and stop < len(ix[0])
    rr = random.Random(731834 + seed)
    rng = random.Random(139931 + seed)
    controls = sorted(
        rr.sample([p for p in range(start, stop - 1) if p not in terms], len(terms))
    )
    # Single-layer interchange at each candidate depth.
    early = max(1, (e.n + 1) // 4 - 1)
    late = max(2, 3 * (e.n + 1) // 4 - 1)

    def sl(name):
        k = CONDITIONS.index(name)
        return slice(2 * k, 2 * k + 2)

    swaps = {
        0: [("all_first", list(range(start, stop)))],
        early: [
            ("order_early", terms),
            ("control_early", controls),
            ("end_early", [stop - 1]),
        ],
        late: [("order_late", terms), ("end_late", [stop - 1])],
    }
    selected = {}
    with ExitStack() as stack:
        for j, plans in swaps.items():

            def exchange(mod, inputs, out, plans=plans):
                z = out if torch.is_tensor(out) else out[0]
                y = z.clone()
                for name, where in plans:
                    y[sl(name), where] = z[:2, where].flip(0)
                return y if torch.is_tensor(out) else (y, *out[1:])

            stack.callback(e.m.layers[j].register_forward_hook(exchange).remove)
        for j, items in e.groups.items():
            layer = e.m.layers[j].self_attn
            heads = [h for i, h in items]
            D = layer.head_dim
            H = layer.o_proj.in_features // D
            random_heads = sorted(rng.sample(range(H), len(heads)))
            selected[j] = [heads, random_heads]

            def route(mod, args, heads=heads, random_heads=random_heads, H=H, D=D):
                raw = args[0].clone()
                # Transfer the full pre-projection head write, including self,
                # at the event clause. Use the untouched clean difference once.
                z = raw[:, start:stop].reshape(len(raw), stop - start, H, D)
                difference = z[:2].flip(0).float() - z[:2].float()
                x = difference[:, :, heads]
                y = difference[:, :, random_heads]
                size = lambda a: a.square().sum((1, 2, 3), keepdim=True).sqrt()
                y = y * (size(x) / size(y).clamp(min=1e-10))
                for name, indices, delta in (
                    ("heads", heads, x),
                    ("matched", random_heads, y),
                ):
                    part = z[sl(name)]
                    part[:, :, indices] = (part[:, :, indices].float() + delta).to(
                        z.dtype
                    )
                raw[:, start:stop] = z.flatten(2).clone()
                return (raw, *args[1:])

            stack.callback(layer.o_proj.register_forward_pre_hook(route).remove)
        last = []

        def final(mod, inputs, out):
            last.append((out if torch.is_tensor(out) else out[0])[:, -1])

        stack.callback(e.m.layers[-1].register_forward_hook(final).remove)
        e.m.forward(torch.tensor(ix * len(CONDITIONS), device=e.m.input_device))
        logits = e.m.unembed(transfer(last[0], e.device)).float()
    rank = scores(logits.index_fill(1, e.format, -torch.inf), groups)
    mass = torch.stack([logits[:, ids].logsumexp(1) for ids in groups], 1)
    return dict(
        control=controls,
        early=early,
        late=late,
        heads=selected,
        outputs={
            k: dict(ranks=rank[sl(k)].tolist(), logmass=mass[sl(k)].tolist())
            for k in CONDITIONS
        },
    )


@torch.no_grad()
def run(e):
    tick = time.time()
    for i, r in enumerate(make_pairs()):
        file = e.dest / "flip" / f"{i:04d}.json"
        if file.exists():
            continue
        groups = [tok_forms(e.tok, s) for s in r["countries"]]
        if not all(groups) or set(groups[0]) & set(groups[1]):
            save(file, dict(i=i, case=r, skip="no_distinct_token"))
            continue
        a, b = map(e.encode, r["text"])
        start = len(e.encode(r["text"][0].rsplit(". ", 1)[0] + "."))
        assert a[:start] == b[:start] and len(a) == len(b)
        where = [k for k, (u, v) in enumerate(zip(a, b)) if u != v]
        assert len(where) >= 2 and min(where) >= start and max(where) < len(a) - 1
        answers = []
        for question in r["questions"]:
            full = [e.encode(t + question) for t in r["text"]]
            assert full[0][: len(a)] == a and full[1][: len(b)] == b
            answers.append(forward(e, full, start, len(a), where, i, groups))
        assert (
            answers[0]["heads"] == answers[1]["heads"]
            and answers[0]["control"] == answers[1]["control"]
        )
        save(
            file,
            dict(i=i, case=r, terms=where, start=start, stop=len(a), answers=answers),
        )
        if i % 6 == 0:
            print("FLIP", i + 1, 66, round(time.time() - tick, 1))
    print("FLIP END", round(time.time() - tick, 1))


if __name__ == "__main__":
    if "--volta" in sys.argv:
        from volta import setup

        setup()
    e = Engine(sys.argv[1])
    with staged_dispatch():
        run(e)
