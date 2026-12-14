"""Replay the four full-prefix policies at 200 and extend the earlier FFS orders."""

import numpy as np
import torch
import torch.nn.functional as F
from shared import (
    ANCHORS,
    CASES,
    N,
    NAT,
    OUT,
    candidate_bank,
    candidate_scores,
    exists,
    farthest,
    grade,
    load,
    make_vectors,
    previous,
    save_set,
    setup,
    signature,
    site_scores,
    transported_states,
)


def pick(bank, vecs, site, caps, seed):
    priority = np.random.default_rng(seed).permutation(len(bank))
    scores = [candidate_scores(s, bank) for s in site]
    for cap in caps:
        tail = np.arange(7, cap)
        for key, order in [
            ("attention_current", np.lexsort((priority[tail], -scores[0][tail]))),
            ("attention_all_queries", np.lexsort((priority[tail], -scores[1][tail]))),
            ("uniform", np.argsort(priority[tail])),
        ]:
            yield cap, key, np.r_[np.arange(7), tail[order[: N - 7]]]
        yield cap, "farthest_first", farthest(vecs[:cap], priority[:cap])


def legacy(i, case):
    with np.load(previous.SAVE / f"{i:03d}.npz") as f:
        assert int(f["index"]) == i and f["targets"].tolist() == list(case["labels"])
        names = [tuple(r) for r in f["names"].tolist()]
        pools = f["pools"]
        r = f["recipes"]
        old = f["orders"][:, 2]
        rank = f["ranks"]
        lists = f["top10"]
        priority = np.random.default_rng(int(f["seed"])).permutation(len(r))
        transport = torch.as_tensor(f["transport"], device="cuda")
    idx = names.index(("balanced200", "5", "2", "joint"))
    base = old[idx]
    records = {}
    designs = [
        ("expanded152", ("singles250", "5", "2", "joint")),
        ("singles", ("single", "8", "1", "none")),
    ]
    designs += [
        (f"lag{j}_size{k}", ("singles250", str(j), str(k), "none"))
        for j in (5, 8)
        for k in (2, 4, 6, "mixed")
    ]
    for label, spec in designs:
        row = names.index(spec)
        pool = pools[row]
        pool = pool[pool >= 0]
        assert len(pool) >= N
        prefix = base if label == "expanded152" else old[row]
        assert set(prefix).issubset(pool)
        if label == "expanded152":
            assert set(pools[idx][pools[idx] >= 0]).issubset(pool)
        pool = np.r_[pool[:7], pool[7:][np.argsort(priority[pool[7:]])]]
        rank_in = {int(v): j for j, v in enumerate(pool)}
        chosen = [rank_in[int(v)] for v in prefix]
        x = F.normalize(previous.vectors(transport, r[pool]), dim=1)
        sim = (x @ x.T).cpu().numpy()
        close = sim[:, chosen].max(1)
        close[chosen] = np.inf
        while len(chosen) < N:
            j = int(close.argmin())
            chosen.append(j)
            np.maximum(close, sim[:, j], out=close)
            close[j] = np.inf
        which = pool[chosen]
        records["legacy_ffs/" + label] = (r[which], lists[which], rank[which] <= 10)
    return records


@torch.inference_mode()
def main():
    folder = OUT / "residual"
    folder.mkdir(parents=True, exist_ok=True)
    sig = signature(__file__)
    print("LOADING", torch.cuda.get_device_name(), flush=True)
    model, maps, mask = setup()
    for i, c in enumerate(CASES):
        path = folder / f"{i:03d}.npz"
        if exists(path, sig):
            continue
        seed = 20261211 + 100003 * i
        T = len(c["ids"])
        z = transported_states(i, c, maps)
        e = load(NAT / "test" / f"{i:03d}.pt")
        assert e["ids"] == c["ids"]
        site = site_scores(e["graph"].float().numpy(), e["layers"])
        selected = {}
        for window, n, caps in [
            ("full", T, (200, 1000, 10000)),
            ("last5", min(6, T), (10000,)),
        ]:
            bank = candidate_bank(n, seed)
            x = make_vectors(z, bank)
            for cap, name, ix in pick(bank, x, site, caps, seed + 1601):
                selected[f"{window}/{cap}/{name}"] = bank[ix]
            del x
        # A matched control with no historical positions: seven anchors + 193 current-token layer pairs.
        rng = np.random.default_rng(seed + 1601)
        a, b = np.triu_indices(63, 1)
        take = rng.choice(len(a), 193, replace=False)
        selected["control/current_layer_pairs"] = np.vstack(
            [np.c_[ANCHORS, [-1] * 7], np.c_[a[take], b[take]]]
        )
        recipes = np.stack(list(selected.values()))
        union, inv = np.unique(recipes.reshape(-1, 2), axis=0, return_inverse=True)
        ids, h = grade(model, mask, make_vectors(z, union), c["labels"])
        records = {
            name: (key, ids[sel], h[sel])
            for (name, key), sel in zip(selected.items(), inv.reshape(len(selected), N))
        }
        oldpath = previous.ROOT / "results/qwen-prefix100-v1/prompts" / f"{i:03d}.npz"
        with np.load(oldpath) as f:
            for j, name in enumerate(f["names"].tolist()):
                chosen = f["chosen"][j]
                if not np.array_equal(records[name][0][:100], f["union"][chosen]):
                    raise ValueError(f"Nested selector mismatch: {i} {name}")
                assert np.array_equal(records[name][2][:100], f["hits"][chosen])
        records.update(legacy(i, c))
        save_set(path, c, records, sig)
        if i % 40 == 0:
            print("RESIDUAL CHECKPOINT", i + 1, len(records), flush=True)
    print("COMPLETE RESIDUAL", len(CASES), flush=True)


if __name__ == "__main__":
    main()
