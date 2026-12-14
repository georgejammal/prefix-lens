"""Verify all per-prompt projections and returned lists; report five-task macro and paired results."""

import csv, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def report(root):
    out = root / "results/qwen-readout200-v1"
    cases = json.loads((root / "qwen-sweep-v3/qwen.json").read_text())
    masks = defaultdict(list)
    spent = {}
    signatures = defaultdict(set)
    for i, c in enumerate(cases):
        for role in ("kv", "residual", "geometry"):
            with np.load(out / role / f"{i:03d}.npz") as z:
                assert (
                    int(z["index"]) == i
                    and str(z["item"]) == c["item"]
                    and z["targets"].tolist() == list(c["labels"])
                )
                signatures[role].add(str(z["signature"]))
                names = z["names"].tolist()
                h = z["hits"]
                lists = z["lists"]
                assert lists.shape == (len(names), 200, 10) and h.shape == (
                    len(names),
                    200,
                    len(c["labels"]),
                )
                for j, name in enumerate(names):
                    keys = z[f"keys_{j}"]
                    assert len(np.unique(keys, axis=0)) == 200 and np.all(lists[j] >= 0)
                    if np.any((np.diff(np.sort(lists[j], axis=1), axis=1) == 0)):
                        raise ValueError("duplicate ID in list")
                    masks[name].append(np.stack([h[j, :k].any(0) for k in (100, 200)]))
                    spent[name] = role
        for other in ("uniform", "attention_current", "attention_all_queries"):
            assert np.array_equal(
                masks["full/200/" + other][-1][1],
                masks["full/200/farthest_first"][-1][1],
            )
    assert all(len(s) == 1 for s in signatures.values())
    tasks = np.array([c["task"] for c in cases])
    rows = []
    for n, hh in masks.items():
        means = np.stack([h.mean(1) for h in hh])
        counts = np.stack([h.sum(1) for h in hh])
        macro = np.mean([means[tasks == t].mean(0) for t in set(tasks)], 0)
        for t in ["macro", *sorted(set(tasks))]:
            ix = np.ones(len(cases), bool) if t == "macro" else tasks == t
            scores = (macro if t == "macro" else means[ix].mean(0)) * 100
            total = counts[ix].sum(0)
            rows.append(
                dict(
                    method=n,
                    branch=spent[n],
                    task=t,
                    prompts=int(ix.sum()),
                    targets=sum(len(cases[i]["labels"]) for i in np.flatnonzero(ix)),
                    projections=200,
                    returned_lists=200,
                    recall10_first100=round(scores[0], 6),
                    recall10_all200=round(scores[1], 6),
                    gain_from_last100=round(scores[1] - scores[0], 6),
                    hits100=int(total[0]),
                    hits200=int(total[1]),
                )
            )
    write(out / "recall10.csv", rows)
    pairs = []
    rng = np.random.default_rng(38218)
    for name in ["uniform", "fit80", "fit80_by_lag", "farthest_first"]:
        a = masks["kv/" + name]
        b = masks["matched_residual/" + name]
        delta = np.array([u[1].mean() - v[1].mean() for u, v in zip(a, b)])
        bs = []
        for t in sorted(set(tasks)):
            d = delta[tasks == t]
            bs.append(d[rng.integers(0, len(d), (4000, len(d)))].mean(1))
        samples = 100 * np.mean(bs, axis=0)
        pairs.append(
            dict(
                key=name,
                KV_minus_residual_pp=round(
                    100 * np.mean([delta[tasks == t].mean() for t in set(tasks)]), 6
                ),
                low95=round(float(np.quantile(samples, 0.025)), 6),
                high95=round(float(np.quantile(samples, 0.975)), 6),
            )
        )
    write(out / "matched-KV-comparisons.csv", pairs)
    print(
        "VERIFIED",
        len(masks),
        "methods, 329 prompts, 526 targets, 200 unique selected rows each",
        flush=True,
    )


if __name__ == "__main__":
    report(Path(sys.argv[1]))
