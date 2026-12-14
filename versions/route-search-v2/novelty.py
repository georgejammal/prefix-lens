"""Online deflation and an explicitly separate, diversity-adjusted decoding control.
No extra answer-dependent exclusions. All proposals are blind to the benchmark target.
"""

import json, sys, time
from collections import defaultdict
import numpy as np
import torch
from torch.nn import functional as F
from methods import rms, decode
from experiment import prep, views, hit_scores, summarize_scores
from proposals import grid, LENSES, backgrounds, select
from source_data import FIT, OUT, SAVE, raw, freeze, commit


def schedule(n=100, batch=16):
    # Keep vanilla first, then amortize the projection over groups of fresh probes.
    assert n in (100, 200)
    return [slice(0, 7)] + [
        slice(start, min(n, start + batch)) for start in range(7, n, batch)
    ]


def basis(previous, head, gain, mode):
    words, counts = torch.unique(previous.flatten(), sorted=True, return_counts=True)
    if mode == "repeat":
        words = words[counts > 1]
    # Project against the true tied-head direction in the pre-gain feature space.
    return F.normalize(head[words] * gain, dim=1)


def deflate(x, U, scale=1.0, ridge=0.03):
    # Least-squares projection with ridge, using a small system in word space.
    if not len(U):
        return x
    gram = U @ U.T
    gram.diagonal().add_(ridge)
    coeff = torch.linalg.solve_ex(gram, U @ x.T, check_errors=False).result
    return rms(x - scale * (coeff.T @ U))


def projected(v, decoder, cfg):
    head, gain, mask = decoder
    outputs = []
    for sl in schedule(cfg["n"], cfg.get("batch", 16)):
        x = v[sl]
        if outputs:
            u = basis(torch.cat(outputs), head, gain, cfg.get("mode", "all"))
            x = deflate(x, u, cfg.get("scale", 1.0), cfg.get("ridge", 0.03))
        outputs.append(decode(x, head, gain, mask))
    ids = torch.cat(outputs).cpu().numpy()
    return ids


def diversify(v, decoder, penalty=None):
    """Get true raw top tens and a separate policy that discourages reuse.
    Keep first seven raw. Finite penalty is a per-type, once-only logit subtraction.
    The first 1,000 candidates suffice because at most 990 IDs have been emitted.
    """
    head, gain, mask = decoder
    saved = []
    for block in v.split(64):
        logits = F.linear(block * gain, head)
        logits.index_fill_(1, mask, -torch.inf)
        val, ix = logits.topk(1001, dim=1)
        edge = val[:, 999] == val[:, 1000]
        if edge.any():
            ix[edge] = logits[edge].argsort(descending=True, stable=True, dim=1)[
                :, :1001
            ]
        ix = ix[:, :1000].sort(1).values
        val = logits.gather(1, ix)
        idx = val.argsort(descending=True, stable=True, dim=1)
        saved.append((ix.gather(1, idx).int(), val.gather(1, idx)))
    ids = torch.cat([t[0] for t in saved]).cpu().numpy()
    val = torch.cat([t[1] for t in saved]).cpu().numpy()
    return ids, val


def distinct(ids, val, penalty=None):
    # A separate output rule, not a raw top-10 list after the seventh probe.
    seen = np.zeros(int(ids.max()) + 1, dtype=bool)
    lists = []
    for i, (words, scores) in enumerate(zip(ids[:100], val[:100], strict=True)):
        if i < 7:
            take = words[:10]
        elif penalty is None:
            take = words[~seen[words]][:10]
        else:
            reward = scores - penalty * seen[words]
            take = words[np.lexsort((words, -reward))[:10]]
        assert len(take) == 10
        seen[take] = True
        lists.append(take)
    return np.array(lists)


def blueprint(m):
    a = json.loads((OUT / m / "pilot/feedback.json").read_text())
    b = json.loads((OUT / m / "pilot/plan.json").read_text())
    result = {}
    for lens in LENSES:
        cfg = b[lens][max(a[lens], key=lambda k: (a[lens][k][-1], a[lens][k][-2]))]
        # Use recency on both models. Only the fitting bank selects centering.
        cfg = {**cfg, "lo": 0.15, "hi": 0.94, "skip": 1, "recent": 2.0}
        cfg.pop("route", None)
        result[lens] = dict(
            reference=cfg,
            policies={
                "fixed100": dict(mode="raw", n=100),
                "coverage200": dict(mode="raw", n=200),
                "unique": dict(mode="rerank", n=100, penalty=None),
                "penalty2": dict(mode="rerank", n=100, penalty=2.0),
                "penalty5": dict(mode="rerank", n=100, penalty=5.0),
                "deflate": dict(mode="all", n=100),
                "deflate_200": dict(mode="all", n=200),
                "soft": dict(mode="all", n=100, scale=0.5),
                "strong": dict(mode="all", n=100, scale=1.25),
                "small": dict(mode="all", n=100, batch=6),
                "repeat": dict(mode="repeat", n=100),
                "repeat200": dict(mode="repeat", n=200),
                "ridge": dict(mode="all", n=100, ridge=0.5),
            },
        )
    return result


def novelty_predictions(v, decoder, policies):
    maxraw = max(
        (c["n"] for c in policies.values() if c["mode"] in ("raw", "rerank")), default=0
    )
    if maxraw:
        ids, val = diversify(v[:maxraw], decoder)
    result = {}
    for name, c in policies.items():
        n = c["n"]
        if c["mode"] == "raw":
            pred = ids[:n, :10]
        elif c["mode"] == "rerank":
            pred = distinct(ids[:n], val[:n], c["penalty"])
        else:
            pred = projected(v, decoder, c)
        keep = select(pred) if n > 100 else np.arange(n)
        result[name] = (pred, keep)
    return result


@torch.inference_mode()
def main(m, stage):
    plans = blueprint(m)
    folder = OUT / m / stage
    sig = freeze(folder / "plan.json", plans)
    decoder, maps, bank = prep(m)
    scores = {lens: defaultdict(list) for lens in LENSES}
    start = time.time()
    for i in range(FIT[m]):
        path = SAVE / stage / m / "fit" / f"{i:03d}.npz"
        x, r = raw(m, True, i)
        if not path.is_file():
            outputs = {"signature": sig}
            for lens, z in views(x, maps).items():
                bg = backgrounds(z, bank[lens], i)
                spec = plans[lens]
                v, trace = grid(z, *bg, spec["reference"])
                predictions = novelty_predictions(v, decoder, spec["policies"])
                outputs[lens] = np.stack(
                    [ids[keep] for ids, keep in predictions.values()]
                )
                outputs[lens + "_names"] = np.array(list(predictions))
            commit(path, outputs)
        with np.load(path) as f:
            assert str(f["signature"]) == sig
            for lens in LENSES:
                assert f[lens + "_names"].tolist() == list(plans[lens]["policies"])
                ids = f[lens]
                scores[lens][r["task"]].append(
                    hit_scores(
                        dict(
                            ids=ids,
                            chosen=np.broadcast_to(np.arange(100), ids.shape[:2]),
                        ),
                        r["labels"],
                    )
                )
        if i % 10 == 0:
            print(
                "novelty fit", i, "elapsed", round(time.time() - start, 1), flush=True
            )
    report = {l: summarize_scores(scores[l], plans[l]["policies"]) for l in LENSES}
    commit(folder / "feedback.json", report)
    print(
        "DONE", report, "peak GB", torch.cuda.max_memory_allocated() / 1e9, flush=True
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
