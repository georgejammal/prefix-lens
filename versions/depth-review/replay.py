"""Replay saved native pair ranks only. Take the first D eligible triples from the original random order at depth D."""

import numpy as np, json, csv
from pathlib import Path
from collections import defaultdict

out = Path("outputs/depth-review")
allrows = []
for model, n in [("qwen", 63), ("olmo", 31)]:
    folder = Path("outputs/figure1-all-v1") / model
    meta = json.load(open(folder / "cohort.json"))
    rank = np.load(folder / "Jpp.npz")["ranks"]
    offset = 0
    blocks = np.arange(3, n, 4) if model == "qwen" else np.arange(n)
    depths = [5, 8, 16, 32, 48, 63] if model == "qwen" else [5, 8, 16, 24, 31]
    for ix, case in enumerate(meta["cases"]):
        ids = meta["ids"][ix]
        labels = meta["targets"][ix]
        r = rank[offset : offset + len(labels)]
        offset += len(labels)
        with np.load(f"outputs/kv-geometry-v1/{model}/prompts/{ix:03d}.npz") as z:
            assert (
                list(labels) == list(z["targets"])
                and ids == z["ids"].ravel().tolist()
                and case["item"] == str(z["item"])
            )
            c = z["coords"].astype(int)
            scores = z["ranks"]
            ok = (c[:, 1] == c[:, 2]) & (c[:, 1] == c[:, 3]) & (c[:, 4] == c[:, 5])
            a, b, d = c[ok][:, [0, 1, 4]].T
            lookup = np.full((n, n, len(ids)), -1, int)
            lookup[a, b, d] = np.flatnonzero(ok)
            assert (lookup[:, blocks, 0] >= 0).all()
            rng = np.random.default_rng(2026121207 + ix)
            shape = (n, len(blocks), len(ids) - 1)
            count = np.prod(shape)
            order = rng.choice(count, min(10000, count), replace=False)
            if len(order) < count:
                order = np.r_[
                    order, rng.permutation(np.setdiff1d(np.arange(count), order))
                ]
            i, b, d = np.unravel_index(order, shape)
            j = blocks[b]
            d = d + 1
            assert np.array_equal(lookup[i[:1000], j[:1000], d[:1000]], np.arange(1000))
            for depth in depths:
                where = np.flatnonzero((i < depth) & (j < depth))
                keys = where[:depth]
                assert (
                    len(keys) == depth
                    and i[keys].max() < depth
                    and j[keys].max() < depth
                )
                l = lookup[i[keys], j[keys], d[keys]]
                assert l.min() >= 0 and np.unique(l).size == depth
                curr = lookup[i[keys], j[keys], 0]
                # Five uniformly selected J++ layers without replacement (exact expectation).
                good = (r[:, :depth] <= 10).sum(1)
                j5 = 1 - np.maximum(0, 1 - good[:, None] / (depth - np.arange(5))).prod(
                    1
                )
                if depth > 5:
                    allrows.append(
                        dict(
                            model=model,
                            index=ix,
                            item=case["item"],
                            task=case["task"],
                            depth=depth,
                            lists=5,
                            **{
                                "J++": 100 * j5.mean(),
                                "same_layers_self": 100
                                * (scores[curr[:5]].min(0) <= 10).mean(),
                                "prefix": 100 * (scores[l[:5]].min(0) <= 10).mean(),
                            },
                        )
                    )
                metrics = {
                    "J++": (r[:, :depth].min(1) <= 10),
                    "same_layers_self": (scores[curr].min(0) <= 10),
                    "prefix": (scores[l].min(0) <= 10),
                }
                allrows.append(
                    dict(
                        model=model,
                        index=ix,
                        item=case["item"],
                        task=case["task"],
                        depth=depth,
                        lists=depth,
                        **{k: v.mean() * 100 for k, v in metrics.items()},
                    )
                )
            current_pool = lookup[:, blocks, 0].ravel()
            m = len(current_pool)
            assert len(np.unique(current_pool)) == m
            earlier = lookup[i[:m], j[:m], d[:m]]
            metrics = {
                "same_layers_self": (scores[current_pool].min(0) <= 10),
                "prefix": (scores[earlier].min(0) <= 10),
            }
            allrows.append(
                dict(
                    model=model,
                    index=ix,
                    item=case["item"],
                    task=case["task"],
                    depth=n,
                    lists=m,
                    **{k: v.mean() * 100 for k, v in metrics.items()},
                )
            )
    assert offset == len(rank)
with (out / "per-prompt.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=list(allrows[0]))
    w.writeheader()
    w.writerows(allrows)
summary = []
for model, depth, budget in dict.fromkeys(
    (x["model"], x["depth"], x["lists"]) for x in allrows
):
    rows = [
        x
        for x in allrows
        if (x["model"], x["depth"], x["lists"]) == (model, depth, budget)
    ]
    assert len(rows) == (329 if model == "qwen" else 227)
    rng = np.random.default_rng(20261212)
    for baseline in ["J++", "same_layers_self"]:
        if baseline not in rows[0]:
            continue
        grouped = defaultdict(list)
        for row in rows:
            grouped[row["task"]].append([row[baseline], row["prefix"]])
        means = np.mean([np.mean(group, 0) for group in grouped.values()], 0)
        draws = np.mean(
            [
                np.array(group)[
                    rng.integers(len(group), size=(10000, len(group)))
                ].mean(1)
                for group in grouped.values()
            ],
            0,
        )
        lo, hi = np.percentile(draws[:, 1] - draws[:, 0], [2.5, 97.5])
        label = (
            ("J++" if budget == depth else "J++ (expectation over 5 layers)")
            if baseline == "J++"
            else (
                "Self contribution (all layer pairs)"
                if budget != depth
                else "Self contribution (same sampled layers, repeats possible)"
            )
        )
        summary.append(
            dict(
                model=model,
                prompts=len(rows),
                first_blocks=depth,
                readouts=budget,
                baseline=label,
                baseline_recall10=round(means[0], 4),
                prefix_recall10=round(means[1], 4),
                difference_pp=round(means[1] - means[0], 4),
                low95_pp=round(lo, 4),
                high95_pp=round(hi, 4),
            )
        )
with (out / "depth-recall.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=list(summary[0]))
    w.writeheader()
    w.writerows(summary)
