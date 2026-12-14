"""Recombine a place and a relation from two *distinct* activations. No J++ or lens."""

import json, itertools, time, torch
import numpy as np
from torch.nn import functional as F
from paths import initialize, capture, DIR, CACHE, stats
from common import save, digest
from lens_evals.eval_utils import candidate_token_ids
from screen import commit
from replay import replay
from transformers.models.olmo3.modeling_olmo3 import apply_rotary_pos_emb

groups = [
    ("Italy", "Italian", "Rome", ["Milan", "Venice"]),
    ("Spain", "Spanish", "Madrid", ["Barcelona", "Valencia"]),
    ("France", "French", "Paris", ["Lyon", "Bordeaux"]),
    ("Germany", "German", "Berlin", ["Hamburg", "Munich"]),
    ("England", "English", "London", ["Manchester", "Liverpool"]),
]
R = ["official language", "capital city"]
P = "Fact: In the country where {} is located, the {} is"
# B is the unchanged base. C changes city only. T changes task only.
# P splices C up to the relation suffix, T at that suffix. S changes the
# single city token and task words, preserving the base on intervening tokens.
# The final token's own key and value are always endogenous.
POLICIES = list(itertools.product("eT", "BCTPS", "BCTPS")) + [
    ("B", "P", "P"),
    ("C", "P", "P"),
    ("B", "C", "C"),
    ("C", "T", "T"),
]


def schemes(T, city, cut, dev):
    pos = torch.arange(T - 1)
    codes = {"B": 0, "C": 1, "T": 2}
    for k in list(codes):
        codes[k] = torch.full_like(pos, codes[k])
    codes["P"] = torch.where(pos < cut, 1, 2)
    codes["S"] = torch.where(pos == city, 1, torch.where(pos < cut, 0, 2))
    live = []
    for q, k, v in POLICIES:
        live.append(
            torch.stack([torch.full_like(pos, "BCTe".index(q)), codes[k], codes[v]])
        )
    return torch.stack(live).to(dev)


def mix(m, states, routes):
    # Each member of the batch uses a predeclared Q,K,V origin policy.
    L, H, T, D = states[0]["q"].shape
    B = len(routes)
    hx = states[0]["input"][0, -1:].expand(B, -1).contiguous()
    assert all(torch.equal(x["input"][0, -1], hx[0]) for x in states)
    ropes = {
        s: m._text_module.rotary_emb(hx, torch.tensor([[T - 1]], device=hx.device), s)
        for s in set(m._text_module.config.layer_types)
    }
    ij = torch.arange(T - 1, device=hx.device)
    for j, block in enumerate(m.layers):
        a = block.self_attn
        q = a.q_norm(a.q_proj(hx)).view(B, H, 1, D)
        k = a.k_norm(a.k_proj(hx)).view(B, H, 1, D)
        v = a.v_proj(hx).view(B, H, 1, D)
        q, k = apply_rotary_pos_emb(q, k, *ropes[a.attention_type])
        qrows = torch.stack([s["q"][j, :, -1:] for s in states])
        qtag = routes[:, 0, 0]
        q = torch.where((qtag == 3)[:, None, None, None], q, qrows[qtag.clamp(max=2)])

        def read(kv, r, current):
            table = torch.stack([s[kv][j, :, :-1, :].transpose(0, 1) for s in states])
            before = table[r, ij].transpose(1, 2)
            return torch.cat([before, current], dim=2)

        K = read("k", routes[:, 1], k)
        V = read("v", routes[:, 2], v)
        attended = F.scaled_dot_product_attention(q, K, V, scale=a.scaling)
        mid = hx + block.post_attention_layernorm(a.o_proj(attended.reshape(B, H * D)))
        hx = mid + block.post_feedforward_layernorm(block.mlp(mid))
    return hx


def roster():
    return {
        city: (group, [language, capital])
        for group, language, capital, cities in groups
        for city in cities
    }


@torch.no_grad()
def main():
    m = initialize()
    dest = DIR / "crossed"
    meta = json.loads((DIR / "prompts.json").read_text())
    mask = meta["mask"]
    clock = time.monotonic()
    cities = roster()
    questions = {}
    vec = {}
    for place, (country, answers) in cities.items():
        for r, rel in enumerate(R):
            prompt = P.format(place, rel)
            ids = m.encode(prompt)
            tokens = [m.tokenizer.decode([int(i)]) for i in ids[0]]
            city = tokens.index(" " + place)
            t = ids.size(-1)
            cut = t - 3
            assert "".join(tokens[cut:-1]).strip() == rel
            x = capture(m, ids)
            key = place + str(r)
            lp = x["logits"].clone()
            lp[mask] = -torch.inf
            sols = candidate_token_ids(m.tokenizer, answers[r])
            assert sols and not (set(sols) & set(ids[0].cpu().tolist()))
            grade = int(1 + (lp > lp[sols].max()).sum())
            questions[key] = dict(
                place=place,
                country=country,
                task=r,
                prompt=prompt,
                tokens=tokens,
                position=city,
                cut=cut,
                answer=answers[r],
                forms=sols,
                rank=grade,
                word=m.tokenizer.decode([int(lp.argmax())]),
            )
            vec[key] = {
                k: x[k] for k in ["input", "k", "v", "q", "state", "prob", "mlp"]
            }
            print(key, grade, questions[key]["word"])
            del x
    sig = digest("crossed.py")
    save(
        dest / "cases.json",
        dict(
            questions=questions, signature=sig, policies=["".join(p) for p in POLICIES]
        ),
    )
    for name, z in questions.items():
        c = z["place"]
        r = z["task"]
        other_task = c + str(1 - r)
        cut = z["cut"]
        idx = z["position"]
        path = dest / (name + ".json")
        if path.is_file():
            assert json.loads(path.read_text())["signature"] == sig
            continue
        results = []
        assert (
            torch.equal(vec[name]["v"][:, :, :cut], vec[other_task]["v"][:, :, :cut])
            or (
                vec[name]["v"][:, :, :cut].float()
                - vec[other_task]["v"][:, :, :cut].float()
            )
            .abs()
            .mean()
            < 0.002
        )
        for other, (group, _) in cities.items():
            if group == z["country"]:
                continue
            oc = other + str(r)
            target = other + str(1 - r)
            assert [
                j
                for j, (s, p) in enumerate(zip(z["tokens"], questions[oc]["tokens"]))
                if s != p
            ] == [idx]
            assert [
                j
                for j, (s, p) in enumerate(
                    zip(z["tokens"], questions[other_task]["tokens"])
                )
                if s != p
            ] == [cut, cut + 1]
            route = schemes(len(z["tokens"]), idx, cut, m.input_device)
            # Only these three runs can be used in construction. No tensor from target.
            hs = mix(m, [vec[name], vec[oc], vec[other_task]], route)
            logits = m.unembed(hs).float()
            logits[:, mask] = -torch.inf
            grades = {}
            checks = []
            for role, key, control in [
                ("base", name, "eBB"),
                ("city", oc, "eCC"),
                ("task", other_task, "eTT"),
                ("new", target, None),
            ]:
                peak = logits[:, questions[key]["forms"]].amax(1)
                grades[role] = (1 + (logits > peak[:, None]).sum(1)).tolist()
                grades[role + "_logit"] = peak.tolist()
                if control is not None:
                    index = POLICIES.index(tuple(control))
                    checks.append(
                        float(
                            F.cosine_similarity(
                                hs[index].float(),
                                vec[key]["state"][-1, -1].float(),
                                dim=0,
                            )
                        )
                    )
            assert min(checks) > 0.96, checks
            results.append(
                dict(
                    source=name,
                    place_donor=oc,
                    task_donor=other_task,
                    target=target,
                    checks=checks,
                    word=m.tokenizer.batch_decode(logits.argmax(1)[:, None].tolist()),
                    **grades,
                )
            )
        save(path, dict(signature=sig, results=results))
        print("SAVED", name, round(time.monotonic() - clock, 2))
    from transfer import controls

    controls(
        questions,
        vec,
        m,
        mask,
        digest("crossed.py", "transfer.py", "circuit.py", "replay.py"),
    )
    print("COMPLETE", torch.cuda.max_memory_allocated() / 1e9)


if __name__ == "__main__":
    main()
