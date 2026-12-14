"""Lock policies, generate predictions, and do not score any held-out target here."""

import hashlib, json, sys, time
import numpy as np
import torch
from proposals import LENSES, select
from experiment import prep, views, backgrounds
from source_data import OUT, COUNT, raw, freeze, commit, load
from competition import plans as comparison_plans, make_vectors, get_native
from novelty import diversify, distinct
from filters import forward_vectors, Filters


def read(m, stage, f):
    return json.loads((OUT / m / stage / (f + ".json")).read_text())


def best(scores, allowed):
    return sorted(allowed, key=lambda k: (-scores[k][-1], -scores[k][-2], k))[0]


def core_plan(m):
    plan = {}
    base = comparison_plans(m)
    for lens in LENSES:
        controls = {
            k: base[lens][k]
            for k in (
                "seven",
                "current",
                "single",
                "recent",
                "pair",
                "graph",
                "uniform",
                "native",
                "reverse",
                "native_write",
            )
        }
        routes = read(m, "routing", "plan")[lens]
        for k in [
            "native",
            "uniform",
            "value",
            "graph",
            "direct_write",
            "write_sample",
        ]:
            controls["route_" + k] = dict(family="native", config=routes[k])
        # Store independent comparison settings even if two happen to coincide.
        plan[lens] = controls
    learned = read(m, "training", "feedback")
    plan["learned"] = {"init": {"family": "trained", "source": "init"}}
    for name, source in learned["selected"].items():
        p = OUT / m / "training" / (name + ".pt")
        plan["learned"][name] = {
            "family": "trained",
            "source": source,
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        }
    return plan


def networks(m, plans):
    nets = {}
    for name, c in plans.items():
        net = Filters(native=name != "residual")
        if name != "init":
            path = OUT / m / "training" / (name + ".pt")
            assert hashlib.sha256(path.read_bytes()).hexdigest() == c["sha256"]
            net.load_state_dict(load(path))
        nets[name] = net.cuda().eval()
    return nets


def record(v, decoder, family):
    """One set of <=200 raw vocabulary evaluations. No extra evaluations for reranking."""
    assert 7 <= len(v) <= 200 and torch.isfinite(v).all()
    ids, val = diversify(v, decoder)
    n = len(v)
    out = {"raw": ids[:, :10]}
    if family == "cycle":
        take = np.arange(n)
        initial = np.arange(100) % n
    else:
        take = select(ids[:, :10], limit=min(n, 100))
        initial = np.arange(min(n, 100))
    out["plain"] = ids[take, :10]
    out["plainix"] = take.astype(np.int16)
    out["fixed"] = ids[initial[: min(n, 100)], :10]
    out["unique"] = distinct(ids[initial], val[initial])
    out["uniqueix"] = initial.astype(np.int16)
    if n > 100:
        out["coverage_unique"] = distinct(ids[take], val[take])
        out["coverage_uniqueix"] = take.astype(np.int16)
    for k in ["unique", "coverage_unique"]:
        if k not in out:
            continue
        ix = out[k + "ix"]
        # Verify the sparse 1,000-entry ranking is sufficient to certify every selection.
        matches = ids[ix, :, None] == out[k][:, None, :]
        assert matches.any(1).all()
        rank = 1 + matches.argmax(1)
        assert (rank.max(1) <= 10 + 10 * np.arange(len(rank))).all()
        out[k + "rank"] = rank.astype(np.int16)
    return out


def add(archive, prefix, record):
    for k, v in record.items():
        archive[prefix + "__" + k] = v


def predict(m, fit, i, plans, params, nets):
    decoder, maps, bank = params
    x, r = raw(m, fit, i)
    e = get_native(m, fit, i, r)
    archive = dict(index=i, tokens=np.asarray(r["ids"]), task=r["task"], item=r["item"])
    for lens, z in views(x, maps).items():
        bg = backgrounds(z, bank[lens], i if fit else None)
        dedup = {}
        for name, spec in plans[lens].items():
            key = json.dumps(spec, sort_keys=True)
            if key not in dedup:
                v, trace = make_vectors(z, bg, e, maps, lens, spec)
                rec = record(v, decoder, spec["family"])
                rec["trace"] = trace.cpu().numpy()
                dedup[key] = rec
            add(archive, lens + "__" + name, dedup[key])
    for name, net in nets.items():
        v, pos, w = forward_vectors(x.cuda(), e, net)
        rec = record(v, decoder, "trained")
        rec["positions"] = pos.cpu().numpy()
        rec["filters"] = w.cpu().numpy()
        add(archive, "learned__" + name, rec)
    return archive


@torch.inference_mode()
def main(m, stage):
    folder = OUT / m / stage
    if stage == "core":
        plans = core_plan(m)
    else:
        plans = read(m, stage, "frozen")
    sig = freeze(folder / "frozen.json", plans)
    print("LOCKED", m, stage, sig, flush=True)
    nets = networks(m, plans.get("learned", {}))
    params = prep(m)
    start = time.time()
    for i in range(COUNT[m]):
        f = folder / "test" / f"{i:03d}.npz"
        if f.exists():
            with np.load(f) as a:
                assert str(a["signature"]) == sig
            continue
        archive = predict(m, False, i, plans, params, nets)
        archive["signature"] = sig
        commit(f, archive)
        if i % 20 == 0:
            print(
                "generated", i + 1, COUNT[m], round(time.time() - start, 1), flush=True
            )
    commit(
        folder / "complete.json",
        dict(
            signature=sig,
            count=COUNT[m],
            gpu=torch.cuda.get_device_name(),
            peak_gb=torch.cuda.max_memory_allocated() / 1e9,
        ),
    )
    print("DONE", m, stage, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
