"""Measure information movement in native attention without lens directions."""

from paths import initialize, CACHE, DIR, stats, cpu
from replay import specs, masks, replay, native, flags
from common import read, save, digest
from screen import commit
import time, json, math, sys
import torch, numpy as np
import torch.nn.functional as F


def load(case, device):
    # Only load tensors needed for counterfactual attention.
    r = read(CACHE / (case + ".pt"))
    return {
        k: r[k].to(device)
        for k in (
            "ids",
            "input",
            "q",
            "k",
            "v",
            "heads",
            "mlp",
            "prob",
            "state",
            "logits",
        )
    }


def measure(x, y, c):
    q0, k0, v0 = [x[k].float() for k in ("q", "k", "v")]
    q1, k1, v1 = [y[k].float() for k in ("q", "k", "v")]

    def cross(q, k):
        return (
            ((q[:, :, -1:] @ k.transpose(-2, -1)) / math.sqrt(k.size(-1)))
            .squeeze(-2)
            .softmax(-1)
        )

    p = x["prob"][:, :, -1]
    r = y["prob"][:, :, -1]
    assert (cross(q0, k0) - p).abs().max() < 0.001

    def tv(a, b):
        return (a - b).abs().sum(-1) * 0.5

    def head(prob, v):
        return (prob.unsqueeze(-1) * v).sum(-2)

    def norm(u):
        return u.norm(dim=-1)

    # Average both orders, so the two terms sum to the full change in heads.
    mass_change = head(r - p, (v0 + v1) / 2)
    value_change = head((p + r) / 2, v1 - v0)
    delta = head(r, v1) - head(p, v0)
    assert (mass_change + value_change - delta).abs().max() < 0.001

    def qmove(a, b):
        return 1 - F.cosine_similarity(a, b, dim=-1)

    cue = slice(c["start"], c["stop"])
    feats = {
        "cue": p[:, :, cue].sum(-1),
        "suffix": p[:, :, c["stop"] : -1].sum(-1),
        "first": p[:, :, 0],
        "self": p[:, :, -1],
        "peak": p.max(-1).values,
        "entropy": -(p * p.clamp_min(1e-22).log()).sum(-1) / math.log(p.shape[-1]),
        "tv": tv(p, r),
        "tv_q": tv(p, cross(q1, k0)),
        "tv_k": tv(p, cross(q0, k1)),
        "cue_shift": (r - p)[:, :, cue].sum(-1),
        "delta": norm(delta),
        "pattern_term": norm(mass_change),
        "value_term": norm(value_change),
        "pattern_dot": (mass_change * delta).sum(-1),
        "value_dot": (value_change * delta).sum(-1),
        "query_cosdist": qmove(q0[:, :, -1], q1[:, :, -1]),
        "key_cosdist": qmove(k0[:, :, cue], k1[:, :, cue]).mean(-1),
        "value_cosdist": qmove(v0[:, :, cue], v1[:, :, cue]).mean(-1),
        "cue_energy": norm(head(p[:, :, cue], v0[:, :, cue])),
        "write": norm(head(p, v0)),
        "self_energy": norm(head(p[:, :, -1:], v0[:, :, -1:])),
    }
    return feats


def run(m, x, y, c, msk, names, full=True, batch=128):
    outputs = []
    for i in range(0, len(names), batch):
        part = list(names.values())[i : i + batch]
        ms = masks(x, part)
        z = replay(m, x, y, ms)
        outputs.append(z)
    out = torch.cat(outputs)
    fields = [c[k + "_ids"] for k in ("answer", "alt", "concept", "swap")]
    ids = [i for a in fields for i in a]
    # For individual head scans project only the specified concepts and answers.
    # Only group experiments need a full next-token prediction and word rank.
    head = m._lm_head.weight
    W = head if full else head[ids]
    if not full:
        fields = [
            list(range(sum(map(len, fields[:k])), sum(map(len, fields[: k + 1]))))
            for k in range(4)
        ]
    z = m._final_norm(out)
    lp = F.linear(z, W).float()
    peaks = torch.stack([lp[:, i].amax(-1) for i in fields], 1)
    result = {"gap": peaks[:, 1] - peaks[:, 0], "bridge_gap": peaks[:, 3] - peaks[:, 2]}
    if full:
        result["argmax"] = lp.argmax(-1)
        lp[:, msk] = -torch.inf
        result["word"] = lp.argmax(-1)
        result["ties"] = (lp == lp.max(1, keepdim=True).values).sum(1)
        for j, key in enumerate(("old", "new")):
            result[key] = 1 + (lp > peaks[:, j, None]).sum(1)
    result = {k: v.cpu().tolist() for k, v in result.items()}
    return {
        name: {k: v[i] for k, v in result.items()} for i, name in enumerate(names)
    }, out


def block(mask, complement=False):
    return dict(route=(~mask if complement else mask), **flags("k", "v"))


def heads(tables, order, tag, L, H):
    for n in (1, 4, 8, 16, 32, 64):
        loc = torch.zeros(L * H, dtype=torch.bool)
        loc[order[:n]] = True
        for pref, invert in [("keep", False), ("drop", True)]:
            tables[f"{tag}_{pref}_{n}"] = block(loc.view(L, H), invert)


def word_strings(m, rows):
    ids = {r[k] for r in rows.values() for k in ("word", "argmax")}
    labels = {i: m.tokenizer.decode([i]) for i in ids}
    for r in rows.values():
        for k in ("word", "argmax"):
            r[k] = labels[r[k]]


def trace(m, c, x, y, kind, mask, ref):
    L, H, T, D = x["q"].shape
    assert torch.equal(x["ids"][-1], y["ids"][-1])
    base = specs(x, c)
    fq = measure(x, y, c)
    eye = torch.eye(L * H, dtype=torch.bool).reshape(L * H, L, H)
    # A complete sweep of each head/layer as the single input path.
    screen = {"control": {}, **{str(i): block(e) for i, e in enumerate(eye)}}
    R, h = run(m, x, y, c, mask, screen, False)
    step = np.array(
        [R[str(i)]["gap"] - R["control"]["gap"] for i in range(L * H)]
    ).reshape(L, H)
    assert np.isfinite(step).all()
    rng = np.random.default_rng(6229)
    orders = {
        "effect": np.argsort(-step.ravel(), kind="stable"),
        "random": rng.permutation(L * H),
    }
    for k in ["cue", "tv", "delta", "cue_energy", "peak", "value_term", "pattern_term"]:
        orders[k] = np.argsort(-fq[k].cpu().numpy().ravel(), kind="stable")
    if ref is not None:
        orders["cairo"] = ref
    for k, order in orders.items():
        heads(base, order, k, L, H)
    for j in range(10):
        route = torch.zeros(L * H, dtype=torch.bool)
        route[rng.permutation(L * H)[:8]] = True
        base[f"random8_{j}"] = block(route.view(L, H))
    sel = orders["effect"][:8]
    focus = torch.zeros(L * H, dtype=torch.bool)
    focus[sel] = True
    for key in ("k", "v", "q", "qk", "qv", "qkv"):
        base["top8_" + key] = dict(route=focus.view(L, H), **flags(*key))
    for j in range(L):
        base[f"lock_mlp_{j}"] = dict(k=True, v=True, mlp=torch.arange(L) == j)
    base["lock_all_mlp"] = dict(k=True, v=True, mlp=torch.ones(L, dtype=torch.bool))
    rows, decoded = run(m, x, y, c, mask, base)
    word_strings(m, rows)
    check = {}
    for key, obj in [("source", x), ("donor", y)]:
        check[key] = stats(obj["logits"], c, mask, m.tokenizer)
    # Verify selected interventions in separate full-sequence forwards.
    for k in [
        "clean",
        "all",
        "cue_kv",
        "suffix_kv",
        "k",
        "v",
        "q",
        "effect_keep_8",
        "effect_drop_8",
        "effect_keep_32",
        "cue_keep_8",
        "tv_keep_8",
        "delta_keep_8",
    ]:
        check[k] = stats(native(m, x, y, base[k]), c, mask, m.tokenizer)
    if "cairo_keep_8" in base:
        for k in ["cairo_keep_8", "cairo_keep_32", "cairo_drop_32"]:
            check[k] = stats(native(m, x, y, base[k]), c, mask, m.tokenizer)
    check["end_cos"] = [
        float(F.cosine_similarity(decoded[i], t["state"][-1, -1], dim=0))
        for i, t in enumerate([x, y])
    ]
    assert min(check["end_cos"]) > 0.96, check
    data = {k: v.cpu().numpy() for k, v in fq.items()}
    data.update(
        effect=step,
        attention=x["prob"].cpu().numpy(),
        donor_attention=y["prob"].cpu().numpy(),
    )
    info = dict(
        name=c["name"],
        condition=kind,
        source=c["prompt"],
        cue=[c["start"], c["stop"]],
        tokens=c["tokens"],
        rows=rows,
        check=check,
    )
    return info, data, orders["effect"]


@torch.no_grad()
def main():
    sig = digest("paths.py", "circuit.py", "replay.py")
    m = initialize()
    meta = json.loads((DIR / "prompts.json").read_text())
    assert meta["signature"] == digest("paths.py")
    mask = meta["mask"]
    path = DIR / "traces"
    path.mkdir(parents=True, exist_ok=True)
    clock = time.monotonic()
    refs = []
    cases = meta["prompts"]
    core = ["cairo", "moscow", "paulo", "cancun", "rio", "tijuana"]
    plan = (
        [(k, "natural") for k in core]
        + [(k, "all_cue") for k in core + ["trim"]]
        + [(k, "all_past") for k in core + ["trim"]]
        + [(k, "natural") for k in cases if k not in core and cases[k]["peer"]]
    )
    for name, condition in plan:
        tag = name + "-" + condition
        dst = path / (tag + ".json")
        isref = condition == "natural" and name in ("cairo", "moscow")
        if dst.is_file():
            assert json.loads(dst.read_text())["signature"] == sig
            if isref:
                refs.append(np.load(dst.with_suffix(".npz"))["effect"])
            continue
        c = cases[name]
        other = c["peer"] if condition == "natural" else name + "_" + condition
        x = load(name, m.input_device)
        y = load(other, m.input_device)
        ref = None if isref else np.argsort(-np.mean(refs, 0).ravel(), kind="stable")
        info, data, order = trace(m, c, x, y, condition, mask, ref)
        if isref:
            refs.append(data["effect"])
        info.update(signature=sig, donor=other)
        commit(dst.with_suffix(".npz"), **data)
        save(dst, info)
        print(
            "SAVED",
            tag,
            round(time.monotonic() - clock, 1),
            {
                k: info["check"][k]["gap"]
                for k in [
                    "source",
                    "donor",
                    "clean",
                    "all",
                    "q",
                    "k",
                    "v",
                    "cue_kv",
                    "effect_keep_8",
                ]
            },
        )
        del x, y
    from probe_routes import probe

    probe(m, meta)
    print("COMPLETE", torch.cuda.max_memory_allocated() / 1e9)


if __name__ == "__main__":
    main()
