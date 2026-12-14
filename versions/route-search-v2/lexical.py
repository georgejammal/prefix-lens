"""Optional lexical-affinity controls using the model's frozen input and output weights.
100 hidden-state vocabulary projections plus at most two per visible token.
The static self-similarity at each matching input ID is removed from the auxiliary signal.
The fixed benchmark mask on the final scores is unchanged.
"""

import json, sys, time
from collections import defaultdict
import torch
import numpy as np
from safetensors import safe_open
from torch.nn import functional as F
from source_data import FIT, COUNT, ROOT, REV, OUT, SAVE, freeze, commit, raw
from proposals import LENSES, backgrounds
from competition import get_native, make_vectors, plans as comparison_plans
from experiment import prep, views, hit_scores, summarize_scores
from semantic import top
from novelty import distinct


def vocab(m, decoder):
    tag = "Qwen--Qwen3.6-27B" if m == "qwen" else "allenai--Olmo-3-7B-Instruct"
    folder = ROOT / "hf/hub" / ("models--" + tag) / "snapshots" / REV[m]
    idx = json.loads((folder / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    key = (
        "model.language_model.embed_tokens.weight"
        if m == "qwen"
        else "model.embed_tokens.weight"
    )
    with safe_open(str(folder / idx[key]), framework="pt", device="cpu") as f:
        E = f.get_tensor(key).to("cuda", torch.bfloat16)
    W = decoder[0]
    assert E.shape == W.shape

    def geometry(w):
        # Stream centering statistics once, keeping the full Qwen embedding in BF16.
        mean = sum(chunk.float().sum(0) for chunk in w.split(2048)) / len(w)
        norm = torch.cat(
            [(chunk.float() - mean).norm(dim=1) for chunk in w.split(2048)]
        )
        return w, mean, norm.clamp_min(1e-8)

    return geometry(E), geometry(W)


def affinity(source, ids):
    w, mean, norm = source
    x = F.normalize(w[ids].float() - mean, dim=1)
    sim = ((x.to(w.dtype) @ w.T).float() - (x @ mean)[:, None]) / norm
    sim.scatter_(1, ids[:, None], 0.0)
    return standard(sim).clamp(-5, 12)


def standard(x):
    return (x - x.mean(-1, keepdim=True)) / x.std(
        -1, keepdim=True, unbiased=False
    ).clamp_min(1e-7)


def auxiliaries(vocab, visible, mask, e):
    ids = torch.as_tensor(visible, device=mask.device)
    assert 100 + 2 * len(ids) <= 200
    a, b = (affinity(w, ids) for w in vocab)
    allowed = (~torch.isin(ids, mask)).float()
    if allowed.sum() < 1:
        allowed.fill_(1)
    impact = e["write"].float().norm(dim=-1)
    impact = (impact / impact.sum(1, keepdim=True).clamp_min(1e-9)).mean(0)
    strength = allowed * impact.sqrt()

    def average(sim, weight):
        return standard((weight / weight.sum().clamp_min(1e-9))[None] @ sim)

    mean = (a + b) * 0.5
    peaks = mean.masked_fill(~allowed.bool()[:, None], -torch.inf).amax(0, keepdim=True)
    return dict(
        input=average(a, allowed),
        output=average(b, allowed),
        joint=average(mean, allowed),
        native=average(mean, strength),
        peak=standard(peaks),
        anchor=mean,
        none=mean.new_zeros((1, mean.size(1))),
    )


def policies(m):
    bases = comparison_plans(m)
    opts = {"no_affinity": dict(signal="none", scale=0.0)}
    for kind in ["input", "output", "joint", "native", "peak", "anchor"]:
        for scale in [0.18, 0.45, 0.8, 1.25]:
            opts[f"{kind}_{scale}"] = dict(signal=kind, scale=scale)
    return {l: dict(source=bases[l]["recent"], policies=opts) for l in LENSES}


def classified(v, tr, decoder, aux, cfgs):
    W, gain, mask = decoder
    base = (v[:100] * gain) @ W.T
    keep = top(base[:7], mask)
    scores = standard(base[7:])
    answers = {}
    for k, spec in cfgs.items():
        term = aux[spec["signal"]]
        if spec["signal"] == "anchor":
            term = term[tr[7:100, 1].long()]
        combined = (scores + spec["scale"] * term) if spec["scale"] > 0 else base[7:]
        assert torch.isfinite(combined).all()
        ids = torch.cat([keep, top(combined, mask)]).cpu().numpy()
        answers[k + "__plain"] = ids[:, :10]
        answers[k + "__unique"] = distinct(ids, ids)
    return answers


def predict(m, i, fit, params, voc, plans):
    decoder, maps, b = params
    x, r = raw(m, fit, i)
    e = get_native(m, fit, i, r)
    aux = auxiliaries(voc, r["ids"], decoder[-1], e)
    archive = dict(
        index=i,
        item=r["item"],
        task=r["task"],
        tokens=r["ids"],
        cost=100 + 2 * len(r["ids"]),
    )
    for l, z in views(x, maps).items():
        bg = backgrounds(z, b[l], i if fit else None)
        v, tr = make_vectors(z, bg, e, maps, l, plans[l]["source"])
        out = classified(v, tr, decoder, aux, plans[l]["policies"])
        archive[l + "_names"] = np.array(list(out))
        archive[l + "_ids"] = np.stack(list(out.values()))
    return archive, r["labels"] if fit else None


@torch.inference_mode()
def main(m, stage, planner=policies, predictor=predict):
    folder = OUT / m / stage
    plan = planner(m)
    sig = freeze(folder / "plan.json", plan)
    params = prep(m)
    voc = vocab(m, params[0])
    scores = {l: defaultdict(list) for l in LENSES}
    start = time.time()
    for i in range(FIT[m]):
        dest = SAVE / stage / m / "fit" / f"{i:03d}.npz"
        if not dest.is_file():
            r, y = predictor(m, i, True, params, voc, plan)
            commit(dest, dict(signature=sig, **r))
        else:
            _, r = raw(m, True, i)
            y = r["labels"]
        with np.load(dest) as f:
            assert str(f["signature"]) == sig
            names = {}
            for l in LENSES:
                arrays = f[l + "_ids"]
                names[l] = f[l + "_names"].tolist()
                record = dict(
                    ids=arrays, chosen=np.broadcast_to(np.arange(100), arrays.shape[:2])
                )
                scores[l][str(f["task"])].append(hit_scores(record, y))
        if i % 20 == 0:
            print("fit", i, round(time.time() - start, 1), flush=True)
    report = {l: summarize_scores(scores[l], names[l]) for l in LENSES}
    commit(folder / "feedback.json", report)
    solution = {}
    for l, r in report.items():
        chosen = {}
        for suffix in ["__plain", "__unique"]:
            candidates = [
                k for k in r if k.endswith(suffix) and not k.startswith("no_affinity")
            ]
            best = max(candidates, key=lambda k: (r[k][-1], r[k][-2]))
            key = best.split("__")[0]
            chosen[key] = plan[l]["policies"][key]
        solution[l] = dict(source=plan[l]["source"], policies=chosen)
    sig = freeze(folder / "frozen.json", solution)
    print("LOCKED", sig, solution, flush=True)
    for i in range(COUNT[m]):
        dest = folder / "test" / f"{i:03d}.npz"
        if dest.is_file():
            with np.load(dest) as f:
                assert str(f["signature"]) == sig
            continue
        result, _ = predictor(m, i, False, params, voc, solution)
        commit(dest, dict(signature=sig, **result))
        if i % 40 == 0:
            print("test", i, round(time.time() - start, 1), flush=True)
    commit(
        folder / "complete.json",
        dict(
            signature=sig,
            count=COUNT[m],
            peak_gb=torch.cuda.max_memory_allocated() / 1e9,
        ),
    )
    print("DONE", stage, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
