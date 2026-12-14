"""Current token block outputs + native, gated per-source KV writes. No historical residual readouts."""

from collections import Counter, defaultdict
import numpy as np
import torch
from shared import (
    ANCHORS,
    CASES,
    N,
    NAT,
    OUT,
    exists,
    farthest,
    grade,
    load,
    previous,
    save_set,
    setup,
    signature,
)

SEED = 2026121207


# Compare earlier residuals with attention contributions under a 200-list budget.
# Separate selection work from vocabulary projections.


def rms(x):
    return x * (x.square().mean(-1, keepdim=True) + 1e-12).rsqrt()


def prepare(i, is_fit, maps):
    split = "fit" if is_fit else "test"
    if is_fit:
        r = load(previous.STORE / "staged-attention-v1/fit/qwen" / f"{i:03d}.pt")
        assert r["overlap"] > 0.95
        cur = r["states"][:, -1]
    else:
        r = load(previous.SOURCE / f"{i:03d}.pt")
        cur = r["current"]
        assert (
            all(r[k] == CASES[i][k] for k in ("ids", "item", "task"))
            and r["labels"] == CASES[i]["labels"]
        )
    e = load(NAT / split / f"{i:03d}.pt")
    assert r["revision"] == e["revision"] == previous.REV and e["ids"] == r["ids"]
    blocks = np.array(e["layers"])
    use = blocks < 63
    blocks = blocks[use]
    assert len(blocks) == 15 and len(r["ids"]) >= 2
    c = cur.cuda().float()
    jcur = torch.bmm(c[:, None, :], maps.transpose(1, 2)).squeeze(1)
    # The per-source projections were captured from Qwen's native Q/K attention,
    # gated values and output projection. Reverse token order: lag 1 is first.
    w = e["write"][use, :-1].flip(1).cuda().float().contiguous()
    jw = torch.bmm(
        w,
        maps.index_select(0, torch.as_tensor(blocks, device=c.device)).transpose(1, 2),
    )
    mass = e["last"][use, :, :-1].float().mean(1).flip(1).numpy()
    power = w.norm(dim=-1).cpu().numpy()
    seed = SEED + (100000 if is_fit else 0) + i
    rng = np.random.default_rng(seed)
    T = len(r["ids"]) - 1
    dims = (63, len(blocks), T)
    n = min(10000, int(np.prod(dims)))
    triples = np.column_stack(
        np.unravel_index(rng.choice(np.prod(dims), n, replace=False), dims)
    ).astype(np.int32)
    a, b, t = triples.T
    # Compact, fixed geometry features. Train only on the release fitting split.
    bins = (
        a // 16,
        np.minimum(3, (blocks[b] // 16)),
        np.digitize(t + 1, [2, 3, 6]),
        np.minimum(3, (abs(a - blocks[b]) // 12)),
    )
    fi = np.column_stack(
        [
            np.ones(n),
            *[idx == k for idx in bins for k in range(4)],
            *[(bins[0] == x) & (bins[2] == y) for x in range(4) for y in range(4)],
            *[(bins[1] == x) & (bins[2] == y) for x in range(4) for y in range(4)],
        ]
    )
    return r, dict(
        cur={"jpp": jcur, "logit": c},
        write={"jpp": jw, "logit": w},
        triples=triples,
        blocks=blocks,
        attn=mass[b, t],
        strength=power[b, t],
        features=fi.astype(float),
        seed=seed,
    )


def compose(data, coords, lens, weight):
    c = data["cur"][lens]
    w = data["write"][lens]
    anchors = c[list(ANCHORS)]
    a, b, t = torch.as_tensor(coords, device=c.device, dtype=torch.long).T
    return torch.cat([anchors, (1 - weight) * rms(c[a]) + weight * rms(w[b, t])])


def balanced(ordered, coords):
    # Round-robin among earlier token positions, preserving the given priority within each.
    lag = coords[:, 2]
    queues = [ordered[lag[ordered] == k] for k in np.unique(lag)]
    return np.array(
        [q[j] for j in range(max(map(len, queues))) for q in queues if j < len(q)]
    )[: N - 7]


def calibrate(model, mask, maps, folder, sig):
    path = folder / "fit.npz"
    if exists(path, sig):
        with np.load(path) as f:
            return f["coef"]
    examples = []
    held_keys = {(c["task"], c["item"]) for c in CASES}
    seen = set()
    for i in range(80):
        r, d = prepare(i, True, maps)
        key = (r["task"], r["item"])
        assert key not in held_keys and key not in seen
        seen.add(key)
        sel = np.arange(N - 7)
        _, h = grade(
            model, mask, compose(d, d["triples"][sel], "jpp", 0.5), r["labels"]
        )
        # Fit probability of adding target hits beyond the seven current-token anchors.
        y = (h[7:] & ~h[:7].any(0)).mean(1)
        examples.append((r["task"], d["features"][sel], y))
    counts = Counter(t for t, _, _ in examples)
    x = np.vstack([v for _, v, _ in examples])
    y = np.concatenate([v for _, _, v in examples])
    weights = np.concatenate(
        [np.full(len(target), 80 / (5 * counts[t])) for t, _, target in examples]
    )
    penalty = np.eye(x.shape[1]) * 20
    penalty[0, 0] = 0
    coef = np.linalg.solve(x.T @ (x * weights[:, None]) + penalty, x.T @ (y * weights))
    previous.commit(
        path,
        signature=sig,
        coef=coef,
        items=np.array(sorted(seen)),
        calibration_projections=200,
    )
    print("FROZEN: 80 separate calibration prompts", flush=True)
    return coef


def predict(model, mask, d, coef, labels):
    coords = d["triples"]
    n = len(coords)
    ranking = lambda v: np.lexsort((np.arange(n), -v))
    fitted = ranking(d["features"] @ coef)
    mass = ranking(d["attn"])
    power = ranking(d["strength"])
    mixed = compose(d, coords, "jpp", 0.5)
    distance = farthest(mixed, np.arange(len(mixed)))[7:] - 7
    policies = {
        "kv/uniform": np.arange(193),
        "kv/attention": mass[:193],
        "kv/attention_by_lag": balanced(mass, coords),
        "kv/write_strength": power[:193],
        "kv/strength_by_lag": balanced(power, coords),
        "kv/farthest_first": distance,
        "kv/fit80": fitted[:193],
        "kv/fit80_by_lag": balanced(fitted, coords),
    }
    groups = defaultdict(dict)
    for name, ix in policies.items():
        groups["jpp", 0.5][name] = coords[ix]
    for alpha in (0.25, 0.75):
        groups["jpp", alpha][f"kv/fit80_by_lag_w{alpha}"] = coords[
            policies["kv/fit80_by_lag"]
        ]
    for name in ("kv/uniform", "kv/fit80_by_lag"):
        groups["logit", 0.5][name.replace("kv/", "kv_logit/")] = coords[policies[name]]
    # Keep anchor and write block fixed; cyclically move the retained value to a different lag.
    scrambled = coords[policies["kv/fit80_by_lag"]].copy()
    scrambled[:, 2] = (scrambled[:, 2] + 1) % d["write"]["jpp"].shape[1]
    groups["jpp", 0.5]["kv/fit80_shifted_lag"] = scrambled
    records = {}
    for (lens, w), pp in groups.items():
        union, inv = np.unique(
            np.concatenate(list(pp.values())), axis=0, return_inverse=True
        )
        ids, h = grade(model, mask, compose(d, union, lens, w), labels)
        for (name, triples), back in zip(pp.items(), inv.reshape(len(pp), 193)):
            take = np.r_[np.arange(7), 7 + back]
            keys = triples.copy()
            keys[:, 1] = d["blocks"][keys[:, 1]]
            keys[:, 2] += 1
            keys = np.vstack([np.column_stack((ANCHORS, [-1] * 7, [0] * 7)), keys])
            records[name] = (keys, ids[take], h[take])
    return records


@torch.inference_mode()
def main():
    folder = OUT / "kv"
    folder.mkdir(parents=True, exist_ok=True)
    sig = signature(__file__)
    print("LOADING", torch.cuda.get_device_name(), flush=True)
    model, maps, mask = setup()
    coef = calibrate(model, mask, maps, folder, sig)
    for i, c in enumerate(CASES):
        path = folder / f"{i:03d}.npz"
        if exists(path, sig):
            continue
        r, d = prepare(i, False, maps)
        records = predict(model, mask, d, coef, c["labels"])
        save_set(path, c, records, sig)
        if i % 40 == 0:
            print("KV CHECKPOINT", i + 1, len(records), flush=True)
    print("COMPLETE KV", len(CASES), flush=True)


if __name__ == "__main__":
    main()
