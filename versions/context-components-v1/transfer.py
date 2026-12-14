"""Transfer eight heads frozen from Cairo and Moscow to two new prompts per city."""

from circuit import run, block, word_strings
from paths import DIR
from common import save
import numpy as np
import torch, json


def controls(questions, vec, m, mask, tag):
    x0 = np.load(DIR / "traces/cairo-natural.npz")["effect"]
    y0 = np.load(DIR / "traces/moscow-natural.npz")["effect"]
    idx = np.argsort(-(x0 + y0).ravel(), kind="stable")[:8]
    assert idx.tolist() == [
        21 * 32 + 18,
        18 * 32 + 18,
        17 * 32 + 2,
        25 * 32 + 3,
        26 * 32 + 2,
        17 * 32 + 4,
        19 * 32 + 6,
        18 * 32 + 2,
    ]

    def route(order):
        out = torch.zeros(32 * 32, dtype=torch.bool)
        out[order[:8]] = True
        return out.view(32, 32)

    chosen = route(idx)
    rng = np.random.default_rng(41)
    dest = DIR / "transfer"
    for i, (name, c) in enumerate(questions.items()):
        path = dest / (name + ".json")
        if path.is_file():
            continue
        x = vec[name]
        mass = x["prob"][:, :, -1, c["position"]].cpu().numpy().ravel()
        cue = route(np.argsort(-mass, kind="stable"))
        xkeys = torch.arange(len(c["tokens"]) - 1) == c["position"]
        schemes = {
            "clean": {},
            "all": dict(k=True, v=True),
            "fixed": block(chosen),
            "omit": block(chosen, True),
            "attended": block(cue),
            "values": dict(v=True, route=chosen),
            "keys": dict(k=True, route=chosen),
            "only_city": dict(v=True, k=True, route=chosen, pos=xkeys),
            "without_city": dict(v=True, k=True, route=chosen, pos=~xkeys),
        }
        for seed in range(10):
            # Same layer counts as the original eight heads.
            matched = torch.zeros_like(chosen)
            for layer, size in enumerate(chosen.sum(1).tolist()):
                if size:
                    matched[layer, rng.permutation(32)[:size]] = True
            schemes["random_" + str(seed)] = block(matched)
        rows = []
        for other, d in questions.items():
            if d["task"] != c["task"] or d["country"] == c["country"]:
                continue
            spec = dict(
                answer_ids=c["forms"],
                alt_ids=d["forms"],
                concept_ids=c["forms"],
                swap_ids=d["forms"],
            )
            result, _ = run(m, x, vec[other], spec, mask, schemes)
            word_strings(m, result)
            for r in result.values():
                del r["bridge_gap"]
            rows.append(dict(target=other, results=result))
        save(path, dict(name=name, rows=rows, signature=tag))
        if i % 4 == 0:
            print("TRANSFER", name)
