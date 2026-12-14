"""Paired, task-stratified item bootstrap with upstream-compatible recall weightings."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from lens_evals.readout_evals.readout_eval_items import MACRO_EVALS
from lens_evals.readout_evals.readout_eval_scoring import pass_at_k_by_weighting


def summarize(ranks, references=("Jpp",), n_draws=10000, seed=0, confidence=0.95):
    keys = ["eval", "item", "intermediate", "layer"]
    if ranks.duplicated(keys + ["lens"]).any():
        raise ValueError("duplicate ranks for a lens and item/intermediate/layer")
    wide = ranks.pivot(index=keys, columns="lens", values="rank")
    if wide.isna().any().any() or (wide < 1).any().any():
        raise ValueError("missing paired ranks or ranks below 1")
    methods = list(wide.columns)
    if not all(name in methods for name in references):
        raise ValueError("requested reference lens missing")
    layers = frozenset(ranks.layer.unique())
    if not (wide.reset_index().groupby(keys[:3]).size() == len(layers)).all():
        raise ValueError("some pairs lack readout layers")
    best = wide.groupby(keys[:3], sort=True).min()
    upstream = pass_at_k_by_weighting(ranks, [1, 10])
    results = []
    for k in (1, 10):
        rng = np.random.default_rng(seed)
        by_task = {}
        count = 0
        for task in MACRO_EVALS:
            if task not in best.index.get_level_values("eval"):
                raise ValueError(f"missing macro task {task}")
            hits = (best.loc[task] <= k).groupby(level="item").sum()
            sizes = best.loc[task].groupby(level="item").size().to_numpy()
            n = len(sizes)
            count += n
            hits = hits.to_numpy()
            draws = rng.integers(n, size=(n_draws, n))
            per_item = hits / sizes[:, None]
            by_task[task] = {
                "item": (per_item.mean(0), per_item[draws].mean(1)),
                "pair": (
                    hits.sum(0) / sizes.sum(),
                    hits[draws].sum(1) / sizes[draws].sum(1)[:, None],
                ),
                "n": n,
            }
        by_task["macro"] = {
            w: (
                np.mean([by_task[t][w][0] for t in MACRO_EVALS], axis=0),
                np.mean([by_task[t][w][1] for t in MACRO_EVALS], axis=0),
            )
            for w in ("item", "pair")
        }
        by_task["macro"]["n"] = count
        for task, values in by_task.items():
            for weight in ("item", "pair"):
                point, dist = values[weight]
                for j, lens in enumerate(methods):
                    expected = upstream.query(
                        "eval == @task and k == @k and weighting == @weight and lens == @lens"
                    ).pass_at_k.iloc[0]
                    if not np.isclose(expected, point[j], atol=1e-12):
                        raise AssertionError("upstream metric mismatch")
                    for ref in (None, *references):
                        if ref == lens:
                            continue
                        samples = (
                            dist[:, j]
                            if ref is None
                            else dist[:, j] - dist[:, methods.index(ref)]
                        )
                        effect = (
                            point[j]
                            if ref is None
                            else point[j] - point[methods.index(ref)]
                        )
                        tail = (1 - confidence) / 2
                        lo, hi = np.quantile(samples, [tail, 1 - tail])
                        results.append(
                            dict(
                                eval=task,
                                lens=lens,
                                reference=ref or "",
                                k=k,
                                weighting=weight,
                                n_items=values["n"],
                                value_pp=100 * effect,
                                ci_lo_pp=100 * lo,
                                ci_hi_pp=100 * hi,
                                bootstrap_draws=n_draws,
                                seed=seed,
                                confidence=confidence,
                            )
                        )
    return pd.DataFrame(results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("ranks", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--references", nargs="*", default=["Jpp"])
    a = p.parse_args()
    summarize(
        pd.read_csv(a.ranks, keep_default_na=False), references=a.references
    ).to_csv(a.output, index=False)
