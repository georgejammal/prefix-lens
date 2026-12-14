"""Mechanistic case studies. Record native OLMo computations before intervening."""

from pathlib import Path
import sys, json, time
from functools import partial
from contextlib import ExitStack
import torch
from torch.nn import functional as F
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from workspace_lens import get_hf_model
from lens_evals.eval_utils import candidate_token_ids, resolve_swap_token
from lens_evals.causal_evals.probe_swap import probe_swap_formatting_token_ids
from common import HERE, ROOT, OUT, STORE, CHECKPOINTS, read, save, start, digest
from screen import load_maps

DIR = OUT / "olmo" / "routing"
CACHE = STORE / "olmo" / "routing"
RELEASE = (
    Path(__file__).resolve().parents[2]
    / "third_party/jpp_lens/data/jlens/experiments/probe-swap.json"
)
# Equal-length, aligned contrasts without the bridge or the language in the prompt.
LANG = "Fact: The language spoken in the country where {} is located is"
pairs = [
    ("cairo", "Cairo", "Egypt", "Arabic", "moscow", "Moscow", "Russia", "Russian"),
    (
        "paulo",
        "São Paulo",
        "Brazil",
        "Portuguese",
        "cancun",
        "Cancun",
        "Mexico",
        "Spanish",
    ),
    (
        "rio",
        "Rio de Janeiro",
        "Brazil",
        "Portuguese",
        "tijuana",
        "Tijuana",
        "Mexico",
        "Spanish",
    ),
    ("paris", "Paris", "France", "French", "rome", "Rome", "Italy", "Italian"),
    ("tokyo", "Tokyo", "Japan", "Japanese", "beijing", "Beijing", "China", "Chinese"),
    ("berlin", "Berlin", "Germany", "German", "madrid", "Madrid", "Spain", "Spanish"),
    ("athens", "Athens", "Greece", "Greek", "london", "London", "England", "English"),
]


def cases():
    items = {x["name"]: x for x in json.loads(RELEASE.read_text())["items"]}
    r = items["amazon-language"]
    for name, prompt in [("amazon", r["prompt"]), ("trim", r["prompt"].rstrip())]:
        yield dict(
            name=name,
            prompt=prompt,
            concept="Brazil",
            answer="Portuguese",
            swap="Mexico",
            alt="Spanish",
            peer="",
            cue="Amazon River",
            released=name == "amazon",
        )
    for left, city, c, a, right, other, d, b in pairs:
        for name, cue, con, ans, peer, new, alt in [
            (left, city, c, a, right, d, b),
            (right, other, d, b, left, c, a),
        ]:
            prompt = LANG.format(cue)
            release = name in ("cairo", "moscow")
            if release:
                x = items["ex2-city-language-" + cue]
                assert [
                    x[k]
                    for k in (
                        "prompt",
                        "intermediate",
                        "answer",
                        "swap_to",
                        "swap_answer",
                    )
                ] == [prompt, con, ans, new, alt]
            yield dict(
                name=name,
                prompt=prompt,
                concept=con,
                answer=ans,
                swap=new,
                alt=alt,
                peer=peer,
                cue=cue,
                released=release,
            )


def initialize():
    start()
    m = get_hf_model(
        str(CHECKPOINTS["olmo"]), attn_implementation="sdpa", device_map={"": 0}
    )
    m._hf_model.eval().requires_grad_(False)
    assert m.n_layers == 32 and m._lm_head.weight.dtype == torch.bfloat16
    print("MODEL READY")
    return m


def describe(m, c):
    tok = m.tokenizer
    inp = m.encode(c["prompt"])[0].tolist()

    def piece(s):
        return tok(s, add_special_tokens=False).input_ids

    cue = piece(" " + c["cue"])
    index = next(i for i in range(len(inp)) if inp[i : i + len(cue)] == cue)
    for field in ["concept", "swap", "answer", "alt"]:
        c[field + "_ids"] = candidate_token_ids(tok, c[field])
        c[field + "_id"] = resolve_swap_token(tok, c[field])[0]
        assert c[field + "_ids"] and c[field + "_id"] in c[field + "_ids"]
    assert not set(c["concept_ids"] + c["swap_ids"]) & set(inp)
    return dict(
        c,
        ids=inp,
        tokens=[tok.decode([i]) for i in inp],
        start=index,
        stop=index + len(cue),
    )


def stats(logits, c, mask, tok):
    word = logits.float().clone()
    word[..., mask] = -torch.inf
    old = word[..., c["answer_ids"]].amax(-1)
    new = word[..., c["alt_ids"]].amax(-1)
    assert word.ndim == 1
    return dict(
        old=int((word > old).sum() + 1),
        new=int((word > new).sum() + 1),
        gap=float(new - old),
        word=tok.decode([int(word.argmax())]),
        greedy=tok.decode([int(logits.argmax())]),
        tied=int((word == word.max()).sum()),
    )


def capture(m, ids, edit=None):
    out = {}

    def hook(j, tag, mod, inp, value):
        if tag == "state":
            out[j, "input"] = inp[0][0]
            if edit is not None:
                value = edit(j, value)
        if tag == "att_raw":
            out[j, "heads"] = inp[0][0]
        if tag == "mlp_raw":
            out[j, "channels"] = inp[0][0]
        if tag == "gate":
            out[j, "mid"] = inp[0][0]
        out[j, tag] = value[0]
        return value

    sdpa = ALL_ATTENTION_FUNCTIONS["sdpa"]

    def tap(mod, q, k, v, *args, **kw):
        j = mod.layer_idx
        assert q.shape == k.shape == v.shape and (
            not mod.sliding_window or ids.size(-1) <= mod.sliding_window
        )
        out[j, "q"], out[j, "k"], out[j, "v"] = q[0], k[0], v[0]
        return sdpa(mod, q, k, v, *args, **kw)

    with ExitStack() as hooks:
        ALL_ATTENTION_FUNCTIONS["sdpa"] = tap
        hooks.callback(ALL_ATTENTION_FUNCTIONS.__setitem__, "sdpa", sdpa)
        for j, b in enumerate(m.layers):
            a = b.self_attn
            for tag, sub in [
                ("state", b),
                ("q_pre", a.q_proj),
                ("k_pre", a.k_proj),
                ("att_raw", a.o_proj),
                ("att", b.post_attention_layernorm),
                ("gate", b.mlp.gate_proj),
                ("up", b.mlp.up_proj),
                ("mlp_raw", b.mlp.down_proj),
                ("mlp", b.post_feedforward_layernorm),
            ]:
                hooks.callback(sub.register_forward_hook(partial(hook, j, tag)).remove)
        h = m.forward(ids).last_hidden_state
    L = len(m.layers)
    x = {tag: torch.stack([out[j, tag] for j in range(L)]) for i, tag in out if i == 0}
    q, k, v = [x[a].float() for a in ("q", "k", "v")]
    tri = torch.ones(q.size(-2), q.size(-2), dtype=torch.bool, device=q.device).triu(1)
    x["prob"] = (
        ((q @ k.transpose(-1, -2)) * m.layers[0].self_attn.scaling)
        .masked_fill(tri, -torch.inf)
        .softmax(-1)
    )
    recon = (x["prob"] @ v).transpose(1, 2).flatten(2)
    x["cosine"] = F.cosine_similarity(recon, x["heads"].float(), dim=-1)
    assert x["cosine"].min() > 0.999 and torch.equal(x["state"][:-1], x["input"][1:])
    assert torch.equal(x["input"] + x["att"], x["mid"])
    if edit is None:
        assert torch.equal(x["mid"] + x["mlp"], x["state"])
    x["logits"] = m._lm_head(h[0, -1]).float()
    x["ids"] = ids[0]
    return x


def cpu(x):
    return {k: v.contiguous().cpu() for k, v in x.items()}


def basis(m, maps, c):
    return torch.stack(
        [
            F.normalize(m._lm_head.weight[c[t + "_id"]].float() @ maps, dim=-1)
            for t in ("concept", "swap")
        ],
        -1,
    )


def clamp(x, atoms, indices, layers, scale=1.0):
    pinv = torch.linalg.pinv(atoms)
    clean = x["state"][: len(atoms)].float()
    coords = clean @ pinv.transpose(1, 2)
    target = coords.flip(-1) * scale
    pos = torch.as_tensor(indices, device=atoms.device, dtype=torch.long)

    def edit(j, val):
        if j not in layers:
            return val
        A = atoms[j]
        z = val[:, pos].float()
        diff = target[j, pos] - (z @ pinv[j].T)
        y = val.clone()
        y[:, pos] = (z + diff @ A.T).to(val.dtype)
        return y

    return edit


@torch.no_grad()
def main():
    m = initialize()
    mask = probe_swap_formatting_token_ids(m)
    maps = load_maps("olmo")
    dev = m.input_device
    recs = {c["name"]: describe(m, c) for c in cases()}
    for c in recs.values():
        if c["peer"]:
            peer = recs[c["peer"]]
            assert (
                len(peer["ids"]) == len(c["ids"])
                and peer["start"] == c["start"]
                and peer["stop"] == c["stop"]
            ), (peer["tokens"], c["tokens"])
            assert [
                i for i, (a, b) in enumerate(zip(peer["ids"], c["ids"])) if a != b
            ] == list(range(c["start"], c["stop"]))
    sig = digest("paths.py")
    save(DIR / "prompts.json", dict(prompts=recs, signature=sig, mask=mask))
    t = time.monotonic()
    for name, c in recs.items():
        ids = torch.tensor([c["ids"]], device=dev)
        path = DIR / (name + ".json")
        if path.exists():
            assert json.loads(path.read_text())["signature"] == sig
            continue
        src = capture(m, ids)
        save(CACHE / (name + ".pt"), cpu(src))
        A = basis(m, maps, c)
        assert (
            A.shape == (31, 4096, 2)
            and (A[:, :, 0] * A[:, :, 1]).sum(-1).abs().max() < 0.999
        )
        rows = {}

        def keep(k, x):
            rows[k] = stats(x["logits"], c, mask, m.tokenizer)

        keep("clean", src)
        cue = list(range(c["start"], c["stop"]))
        locs = {
            "cue": cue,
            "after": list(range(c["stop"], ids.size(-1) - 1)),
            "final": [ids.size(-1) - 1],
            "past": list(range(1, ids.size(-1) - 1)),
            "dense": list(range(1, ids.size(-1))),
        }
        for grid, ll in [("seven", list(range(4, 29, 4))), ("all", list(range(31)))]:
            for tag, pos in locs.items():
                if not pos:
                    continue
                key = grid + "_" + tag
                y = capture(m, ids, clamp(src, A, pos, ll))
                keep(key, y)
                if (
                    grid == "all"
                    and tag in ("cue", "past", "dense")
                    and name
                    in ("cairo", "moscow", "paulo", "cancun", "rio", "tijuana", "trim")
                ):
                    save(CACHE / (name + "_" + key + ".pt"), cpu(y))
                del y
        save(path, dict(signature=sig, cosine=float(src["cosine"].min()), scores=rows))
        print(
            name,
            rows["clean"],
            {k: v["new"] for k, v in rows.items()},
            round(time.monotonic() - t, 1),
        )
        del src
    print("COMPLETE", torch.cuda.max_memory_allocated() / 1e9)


if __name__ == "__main__":
    main()
