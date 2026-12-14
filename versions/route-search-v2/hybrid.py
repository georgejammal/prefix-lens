"""Refine the semantic signal using fit-only feedback.
Always use exactly 100 raw rows. At most 2T+2 extra word-affinity rows are used.
"""

import sys, json
import numpy as np
import torch
from torch.nn import functional as F
from source_data import OUT, raw
from experiment import views, backgrounds
from competition import get_native, make_vectors, plans as comparison_plans
from lexical import auxiliaries, standard, top
from novelty import distinct


def options(m):
    baseline = comparison_plans(m)
    feedback = json.loads((OUT / m / "lexical/feedback.json").read_text())
    out = {}
    for lens, scores in feedback.items():
        win = max(
            (k for k in scores if k.endswith("__unique") and not k.startswith("no_")),
            key=lambda k: scores[k][-1],
        )
        branch, scale = win.split("__")[0].rsplit("_", 1)
        policies = {}
        for kind in [
            "input",
            "output",
            "joint",
            "native",
            "anchor",
            "latent",
            "blend",
            "vary",
        ]:
            for scale in (0.1, 0.25, 0.5) if kind == "anchor" else (0.3, 0.8, 1.5, 2.4):
                policies[f"{kind}_{scale}"] = dict(signal=kind, scale=scale)
        for scale in [0.08, 0.15, 0.4, 0.6, 1.0, 1.25, 1.9, 3.5]:
            policies[f"{branch}_{scale}"] = dict(signal=branch, scale=scale)
        out[lens] = dict(source=baseline[lens]["recent"], policies=policies)
    return out


def retrieve(v, tr, dec, aux, visible, cfg):
    head, gain, mask = dec
    raw = (v[:100] * gain) @ head.T
    orig = top(raw, mask)
    # Use a single prompt prototype. Give a word at most one vote across views.
    ids = orig[:, :5].long().flatten().unique()
    ids = ids[~torch.isin(ids, torch.as_tensor(visible, device=v.device))]
    proto = (
        F.normalize(head[ids], dim=-1).mean(0, keepdim=True)
        if len(ids)
        else head[:1] * 0
    )
    latent = standard(proto @ head.T)
    base = standard(raw[7:])
    posterior = dict(aux)
    posterior["latent"] = latent
    posterior["blend"] = standard(
        0.5 * aux["output"] + 0.25 * aux["input"] + 0.25 * latent
    )
    posterior["vary"] = torch.cat([aux["output"], aux["input"], aux["native"], latent])[
        torch.arange(93, device=v.device) % 4
    ]
    answers = {}
    for name, c in cfg.items():
        term = posterior[c["signal"]]
        if c["signal"] == "anchor":
            term = term[tr[7:100, 1].long()]
        x = base + c["scale"] * term
        assert torch.isfinite(x).all()
        nums = torch.cat([orig[:7], top(x, mask)]).cpu().numpy()
        answers[name + "__plain"] = nums[:, :10]
        answers[name + "__unique"] = distinct(nums, nums)
    return answers


def predict(m, i, fit, params, voc, plans):
    decoder, maps, b = params
    x, r = raw(m, fit, i)
    e = get_native(m, fit, i, r)
    aux = auxiliaries(voc, r["ids"], decoder[-1], e)
    count = 101 + 2 * len(r["ids"])
    assert count <= 200
    archive = dict(index=i, item=r["item"], task=r["task"], tokens=r["ids"], cost=count)
    for l, z in views(x, maps).items():
        bg = backgrounds(z, b[l], i if fit else None)
        v, tr = make_vectors(z, bg, e, maps, l, plans[l]["source"])
        out = retrieve(v, tr, decoder, aux, r["ids"], plans[l]["policies"])
        archive[l + "_names"] = np.array(list(out))
        archive[l + "_ids"] = np.stack(list(out.values()))
    return archive, r["labels"] if fit else None


if __name__ == "__main__":
    from lexical import main

    main(sys.argv[1], sys.argv[2], options, predict)
