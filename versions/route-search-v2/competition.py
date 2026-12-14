"""Separate conditional and unconditional vocabulary ranking on identical sets of probes.
The current-only and seven-only schedules repeat hidden states only for the no-repeat controls.
"""

import json, sys, time
from collections import defaultdict
import numpy as np
import torch
from proposals import order, grid, backgrounds, select, LENSES
from novelty import diversify, distinct
from stratified import systematic
from routes import native_grid
from experiment import prep, views, hit_scores, summarize_scores
from source_data import FIT, OUT, SAVE, cache, load, raw, freeze, commit


def plans(m):
    base = json.loads((OUT / m / "novelty/plan.json").read_text())
    cfg = {}
    for lens in LENSES:
        recent = base[lens]["reference"]
        make = lambda kind, **extra: dict(kind=kind, base=recent, **extra)
        cfg[lens] = {
            "seven": dict(family="cycle", seven=True),
            "current": dict(family="cycle", seven=False),
            "recent": dict(family="grid", config=recent),
            "single": dict(family="grid", config=recent | dict(shares=[0.0])),
            "mixture": dict(
                family="grid", config=recent | dict(shares=[0.32, 0.5, 0.67])
            ),
            "pair": dict(family="grid", config=recent | dict(route="pair")),
            "graph": dict(family="grid", config=recent | dict(route="diffusion")),
            "uniform": dict(family="grid", config=recent | dict(route="uniform")),
            "reverse": dict(family="native", config=make("reverse")),
            "native": dict(family="native", config=make("native")),
            "native_write": dict(family="native", config=make("write", resample=True)),
            "native_value": dict(family="native", config=make("value", resample=True)),
            "native_graph": dict(family="native", config=make("graph", resample=True)),
            "strata": dict(family="strata", config={}),
            "late": dict(family="strata", config=dict(band=[0.4, 0.98], exponent=1.6)),
            "focus": dict(
                family="strata",
                config=dict(exponent=2.0, mix=0.15, band=[0.18, 0.87], current=12),
            ),
            "early": dict(
                family="strata", config=dict(band=[0.08, 0.65], exponent=1.5)
            ),
            "equal": dict(family="strata", config=dict(share=0.5, mix=0.15)),
            "triple": dict(family="strata", config=dict(second="random", extra=0.4)),
            "local": dict(family="strata", config=dict(second="lookback", extra=0.4)),
            "layer": dict(family="strata", config=dict(second="layer", extra=0.4)),
        }
    return cfg


def make_vectors(z, bg, e, maps, lens, spec):
    family = spec["family"]
    if family == "grid":
        return grid(z, *bg, spec["config"])
    if family == "native":
        return native_grid(z, *bg, e, maps, lens, spec["config"])
    if family == "strata":
        return systematic(z, *bg, e, maps, lens, spec["config"])
    if family == "cycle":
        layers = order(z.size(1))[:7] if spec["seven"] else order(z.size(1))
        depth = torch.tensor(layers, device=z.device)
        info = torch.stack(
            [depth * 0, depth * 0 + len(z) - 1, depth, depth, depth * 0], 1
        )
        return z[-1, depth], info.float()
    raise ValueError(family)


def full_outputs(v, decoder):
    assert 7 <= len(v) <= 200 and torch.isfinite(v).all()
    ids, val = diversify(v, decoder)
    first = np.arange(100) % len(v)
    selected = select(ids[:, :10]).astype(np.int64) if len(v) >= 100 else first
    pools = {
        "plain": (ids[selected, :10], selected),
        "unique": (distinct(ids[first], val[first]), first),
    }
    if len(v) > 100:
        pools["coverage_unique"] = (distinct(ids[selected], val[selected]), selected)
        pools["fixed"] = (ids[first, :10], first)
    return pools


def score_entries(outputs, labels):
    ids = np.stack([v[0] for v in outputs.values()])
    z = hit_scores(
        dict(ids=ids, chosen=np.broadcast_to(np.arange(100), ids.shape[:2])), labels
    )
    return z


def get_native(m, fit, i, r):
    e = load(cache(m, fit, i))
    assert e["ids"] == r["ids"]
    return {k: v.cuda() if torch.is_tensor(v) else v for k, v in e.items()}


@torch.inference_mode()
def run(m, stage, specs, provider=None):
    folder = OUT / m / stage
    sig = freeze(folder / "plan.json", specs)
    decoder, maps, bank = prep(m)
    start = time.time()
    scores = {l: defaultdict(list) for l in LENSES}
    names = {}
    for i in range(FIT[m]):
        path = SAVE / stage / m / "fit" / f"{i:03d}.npz"
        x, r = raw(m, True, i)
        if not path.is_file():
            outputs = {"signature": sig}
            e = get_native(m, True, i, r)
            for lens, z in views(x, maps).items():
                bg = backgrounds(z, bank[lens], i)
                records = {}
                if provider is None:
                    for k, c in specs[lens].items():
                        v, trace = make_vectors(z, bg, e, maps, lens, c)
                        results = full_outputs(v, decoder)
                        records.update(
                            {k + "__" + name: row for name, row in results.items()}
                        )
                else:
                    records = provider(
                        z, bg, e, maps, lens, specs[lens], decoder, r["ids"]
                    )
                outputs[lens] = np.stack([v[0] for v in records.values()])
                outputs[lens + "_names"] = np.array(list(records))
            commit(path, outputs)
        with np.load(path) as f:
            assert str(f["signature"]) == sig
            for lens in LENSES:
                keys = f[lens + "_names"].tolist()
                if lens in names:
                    assert names[lens] == keys
                names[lens] = keys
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
            print(stage, i, "elapsed", round(time.time() - start, 1), flush=True)
    report = {l: summarize_scores(scores[l], names[l]) for l in LENSES}
    commit(folder / "feedback.json", report)
    for l, d in report.items():
        print("LEADER", l, sorted(d.items(), key=lambda k: -k[1][-1])[:3], flush=True)
    print("DONE", stage, "peak GB", torch.cuda.max_memory_allocated() / 1e9, flush=True)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], plans(sys.argv[1]))
