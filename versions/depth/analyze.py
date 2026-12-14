"""Summarize clipped top-ten ranks with item pairing and equal task weights."""

from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd

PAPER = {8, 16, 24, 32, 40, 48, 56}
TASKS = ["multihop", "multilingual", "typo", "association", "poetry"]
SCHEMES = [
    "seven",
    "all",
    "adjacent-1",
    "adjacent-2",
    "adjacent-5",
    "shuffled-1",
    "shuffled-2",
    "shuffled-5",
]
BOOT = 20000


def extract(path):
    with np.load(path, allow_pickle=False) as d:
        ranks = d["ranks"]
        keys = pd.DataFrame(d["pairs"], columns=["eval", "item", "intermediate"])
        mode, left, right, num = d["points"].T
    left, right, num = (x.astype(int) for x in (left, right, num))
    real = mode == "real"
    assert set(left[real]) == set(range(63)) and np.array_equal(left[real], right[real])
    assert (
        len(left) == 683
        and ranks.shape == (683, 526)
        and ranks.max() == 11
        and ranks.min() >= 1
    )
    rows = []
    for name in SCHEMES:
        selected = real.copy()
        if name == "seven":
            selected &= np.isin(left, list(PAPER))
        elif name != "all":
            family, count = name.split("-")
            nums = {"1": [3], "2": [2, 4], "5": [1, 2, 3, 4, 5]}[count]
            selected |= (mode == family) & np.isin(num, nums)
        data = keys.copy()
        r = ranks[selected]
        best = r.argmin(axis=0)
        data["best_rank_capped_11"] = r.min(axis=0)
        data["layer_from"] = left[selected][best]
        data["layer_to"] = right[selected][best]
        data["sixths"] = num[selected][best]
        data["hit"] = data.best_rank_capped_11 <= 10
        data["scheme"] = name
        data["positions"] = int(sum(selected))
        rows.append(data)
    # Compare every measured target-by-layer hit on the seven endpoint layers with the frozen archive.
    paper_rows = []
    for i in np.flatnonzero(real & np.isin(left, list(PAPER))):
        paper_rows.append(keys.assign(layer=left[i], current_rank=ranks[i]))
    return pd.concat(rows), pd.concat(paper_rows)


def bootstrap(per_item):
    by_task = {}
    rng = np.random.default_rng(0)
    for t in TASKS:
        h = per_item.xs(t, level="eval").to_numpy()
        draws = rng.integers(0, len(h), size=(BOOT, len(h)))
        by_task[t] = (h.mean(0), h[draws].mean(1))
    by_task["macro"] = (
        np.mean([v[0] for v in by_task.values()], axis=0),
        np.mean([v[1] for v in by_task.values()], axis=0),
    )
    return by_task


def summarize(folder, outputs, archive):
    records = []
    audit = []
    per_target = []
    originals = pd.read_csv(archive, keep_default_na=False)
    baseline_names = {"J++": "Jpp", "Tuned": "Tuned", "Logit": "logit"}
    for path in sorted(folder.glob("*.npz")):
        method = path.stem
        result, singles = extract(path)
        raw = originals[originals.lens == baseline_names[method]]
        paired = singles.merge(
            raw, on=["eval", "item", "intermediate", "layer"], validate="one_to_one"
        )
        assert len(paired) == 3682
        a = paired["rank"] <= 10
        b = paired.current_rank <= 10
        item_original = (
            paired.assign(hit=a)
            .groupby(["eval", "item", "intermediate"])
            .hit.any()
            .groupby(["eval", "item"])
            .mean()
            .groupby("eval")
            .mean()
            .mean()
        )
        audit.append(
            dict(
                lens=method,
                compared_observations=len(paired),
                top10_agreement=float((a == b).mean()),
                archive_recall=100 * item_original,
            )
        )
        if (a == b).mean() < 0.99:
            raise ValueError(f"{method} endpoint disagreement {(a != b).sum()}")
        result["lens"] = method
        per_target.append(result)
        per_item = (
            result.groupby(["eval", "item", "scheme"])
            .hit.mean()
            .unstack()
            .reindex(columns=SCHEMES)
        )
        assert len(per_item) == 329 and not per_item.isna().any().any()
        by_task = bootstrap(per_item)
        pos = result.groupby("scheme").positions.first()
        for t, (points, draws) in by_task.items():
            subset = result if t == "macro" else result[result["eval"] == t]
            hit_matrix = subset.pivot(
                index=["eval", "item", "intermediate"], columns="scheme", values="hit"
            )
            for i, name in enumerate(SCHEMES):
                refs = [None]
                if name != "seven":
                    refs.append("seven" if name == "all" else "all")
                if name.startswith("adjacent"):
                    refs.append(name.replace("adjacent", "shuffled"))
                for ref in refs:
                    j = SCHEMES.index(ref) if ref else None
                    distribution = (
                        draws[:, i] if ref is None else draws[:, i] - draws[:, j]
                    )
                    estimate = points[i] if ref is None else points[i] - points[j]
                    q = np.quantile(distribution, [0.025, 0.975])
                    records.append(
                        dict(
                            lens=method,
                            task=t,
                            scheme=name,
                            reference=ref or "",
                            positions=pos[name],
                            estimate_pp=100 * estimate,
                            lower_pp=100 * q[0],
                            upper_pp=100 * q[1],
                            hits=int(hit_matrix[name].sum()),
                            new_pairs=int((hit_matrix[name] & ~hit_matrix[ref]).sum())
                            if ref
                            else None,
                            lost_pairs=int((~hit_matrix[name] & hit_matrix[ref]).sum())
                            if ref
                            else None,
                        )
                    )
    outputs.mkdir(exist_ok=True, parents=True)
    score = pd.DataFrame(records)
    score.to_csv(outputs / "scores.csv", index=False)
    pd.concat(per_target, ignore_index=True).to_csv(
        outputs / "target-ranks.csv.gz", index=False
    )
    pd.DataFrame(audit).to_csv(outputs / "endpoint-check.csv", index=False)
    print(
        score.query('task=="macro" and reference==""')[
            ["lens", "scheme", "estimate_pp", "hits"]
        ].to_string(index=False)
    )
    print(
        score.query('task=="macro" and scheme=="adjacent-5" and reference!=""')[
            [
                "lens",
                "reference",
                "estimate_pp",
                "lower_pp",
                "upper_pp",
                "new_pairs",
                "lost_pairs",
            ]
        ].to_string(index=False)
    )
    print(pd.DataFrame(audit).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("outputs", type=Path)
    p.add_argument("archive", type=Path)
    args = p.parse_args()
    summarize(args.folder, args.outputs, args.archive)
