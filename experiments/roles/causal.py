"""OLMo only. Interchange how attention is split BETWEEN two city spans, with
their total weight and both internal token distributions held fixed.
The converse donor has the same order, subject, cities and question.
"""

from measure import *
from functools import partial
from collections import defaultdict

cfg = json.loads((HERE / "olmo-edits.json").read_text())
arms = ["base", "one", "answer", "matched", "city", "earlier", "prefix", "pre", "sham"]
patch = {i: defaultdict(list) for i in range(32)}
for k, name in enumerate(arms):
    for t in cfg.get(name, cfg["answer"] if name in ["pre", "sham"] else []):
        patch[t // 32][k].append(t % 32)


@torch.inference_mode()
def trial(e, rows, ends, bank):
    B = len(rows)
    A = len(arms)
    T = len(rows[0]["ids"])
    pos = ends - 1
    Q = rows[0]["stage"]
    assert all(len(r["ids"]) == T and r["stage"] == Q for r in rows)
    x = torch.tensor([r["ids"] for r in rows], device=e.device).repeat(A, 1)
    spans = torch.zeros(B, 2, T, device=e.device)
    for i, r in enumerate(rows):
        for k, (l, u) in enumerate(r["spans"]):
            spans[i, k, l:u] = 1.0
    ix = torch.tensor([r["i"] - 224 for r in rows], device=e.device)
    donor = ix ^ 3
    layers = [j for j, d in patch.items() if d]
    store = {}
    stamp = "causal_observe"
    sdpa = ALL_ATTENTION_FUNCTIONS["sdpa"]

    def observe(mod, q, k, v, *args, **kwargs):
        store[mod.layer_idx] = (q, k, v)
        return sdpa(mod, q, k, v, *args, **kwargs)

    compare = []

    def edit(j, mod, args):
        q, k, v = store.pop(j)
        assert q.shape == k.shape == v.shape and q.shape[1] == 32
        b = e.m.layers[j].self_attn
        heads = [h for a in patch[j] for h in patch[j][a]]
        slots = [a for a in patch[j] for _ in patch[j][a]]
        H = torch.tensor(heads, device=e.device)
        ar = torch.tensor(slots, device=e.device)
        loc = torch.where(ar == arms.index("pre"), pos, T - 1)
        batch = ar[:, None] * B + torch.arange(B, device=e.device)
        query = q[batch, H[:, None], loc[:, None]].float()
        key = k[batch, H[:, None]].float()
        val = v[batch, H[:, None]].float()
        log = (query[:, :, None, :] * key).sum(-1) * b.scaling
        log.masked_fill_(
            torch.arange(T, device=e.device)[None, None, :] > loc[:, None, None],
            -torch.inf,
        )
        wt = log.softmax(-1)[:, :, None, :] * spans[None]
        mass = wt.sum(-1)
        # Replace the conditional fraction on city one, leaving all other tokens
        # unchanged. Later layers use the live recipient's distribution.
        which = torch.where(ar == arms.index("pre"), 0, Q)
        whom = torch.where((ar == arms.index("sham"))[:, None], ix, donor)
        template = bank[which[:, None], whom, j * 32 + H[:, None]]
        frac = template[:, :, 0] / template.sum(-1).clamp_min(1e-30)
        shift = frac * mass.sum(-1) - mass[:, :, 0]
        means = (wt @ val) / mass[:, :, :, None].clamp_min(1e-30)
        dv = shift[:, :, None] * (means[:, :, 0] - means[:, :, 1])
        # At each stage the change is added only to the designated input of W_O.
        z = args[0].clone().view(A * B, T, 32, -1)
        before = z[batch, loc[:, None], H[:, None]].float()
        z[batch, loc[:, None], H[:, None]] = (before + dv).to(z.dtype)
        compare.append(dv.norm(dim=-1).amax(1))
        return (z.flatten(2), *args[1:])

    final = []
    with ExitStack() as st:
        ALL_ATTENTION_FUNCTIONS[stamp] = observe
        st.callback(ALL_ATTENTION_FUNCTIONS.__delitem__, stamp)
        for j in layers:
            a = e.m.layers[j].self_attn
            st.callback(setattr, a, "config", a.config)
            a.config = copy(a.config)
            a.config._attn_implementation = stamp
            st.callback(a.o_proj.register_forward_pre_hook(partial(edit, j)).remove)

        def last(mod, inputs, out):
            final.append((out if torch.is_tensor(out) else out[0])[:, -1])

        st.callback(e.m.layers[-1].register_forward_hook(last).remove)
        e.m.forward(x)
    assert not store and torch.cat(compare).isfinite().all()
    out = e.m.unembed(final[0])
    groups = [v["groups"] for v in rows] * A
    scores = torch.stack(
        [
            torch.stack([logits[ids].max() for ids in pair])
            for pair, logits in zip(groups, out)
        ]
    ).float()
    return scores.view(A, B, 2).transpose(0, 1).cpu().numpy()


def run():
    setup()
    e = Engine("olmo")
    dest = OUT
    dest.mkdir(parents=True, exist_ok=True)
    data = json.loads((HERE / "transfer-prompts.json").read_text())
    bank = torch.tensor(np.load(HERE / "olmo-targets.npz")["mass"], device=e.device)
    batches = defaultdict(list)
    for q in [1, 2]:
        for i, row in enumerate(data):
            donor = data[i ^ 3]
            assert donor["cities"] == row["cities"] and donor["rev"] != row["rev"]
            assert (
                donor["event"].rsplit(". ", 1)[-1].split()[1]
                == row["event"].rsplit(". ", 1)[-1].split()[1]
            )
            event = e.encode(row["event"])
            t = encode(e, row, q)
            assert t["ids"][: len(event)] == event
            batches[q, len(event), len(t["ids"])].append(t)
    tick = time.time()
    n = 0
    for (q, ends, l), rs in sorted(batches.items()):
        for i in range(0, len(rs), 6):
            sub = rs[i : i + 6]
            filename = dest / f"{q}-{ends}-{l}-{i:04d}.json"
            n += len(sub)
            if filename.exists():
                continue
            y = trial(e, sub, ends, bank)
            assert np.isfinite(y).all()
            save(
                filename,
                dict(stage=q, arms=arms, ids=[u["i"] for u in sub], scores=y.tolist()),
            )
            if i % 120 == 0:
                print(
                    "SPLIT",
                    n,
                    1056,
                    "sham difference",
                    abs(y[:, 0] - y[:, -1]).max(),
                    round(time.time() - tick, 1),
                )
    print("DONE", n, time.time() - tick)


if __name__ == "__main__":
    run()
