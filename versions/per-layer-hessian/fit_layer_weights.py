"""Fit shared and layer-specific Hessian scalars using saved, clipped vocabulary ranks."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

TASKS = ("association", "multihop", "multilingual", "poetry", "typo")
FAMILIES = ("self_h", "mixed", "pair_total", "full_plus_pairs")
METHODS = ("J++", "shared", "per_layer", "joint_per_layer")
GROUP = ["task", "item"]
SEED = 47


def folds_for(items, prompts):
    prefix = {}
    for task in TASKS:
        for ex in json.loads((prompts / f"lens-eval-{task}.json").read_text())["items"]:
            text = ex["prompt"]
            if task == "poetry":
                text = text[: text.rindex("\n") + 1]
            norm = " ".join(text.casefold().split())
            prefix[task, ex["name"]] = hashlib.sha256(norm.encode()).hexdigest()
    items = items.copy()
    items["prefix_sha"] = [
        prefix[k] for k in items[GROUP].itertuples(index=False, name=None)
    ]
    assert items.groupby("prefix_sha").split.nunique().max() == 1
    assert items.groupby("prefix_sha").task.nunique().max() == 1
    items["fold"] = -1
    for task, block in items[items.split.eq("eval")].groupby("task"):
        sizes = block.groupby("prefix_sha").size().to_dict()
        # Largest groups first, hash order breaks ties independently of the targets.
        groups = sorted(
            sizes,
            key=lambda g: (
                -sizes[g],
                hashlib.sha256(f"{SEED}/{g}".encode()).hexdigest(),
            ),
        )
        counts = [0] * 5
        assignment = {}
        for g in groups:
            fold = min(range(5), key=lambda j: (counts[j], j))
            assignment[g] = fold
            counts[fold] += sizes[g]
        items.loc[block.index, "fold"] = block.prefix_sha.map(assignment)
    assert items.groupby("prefix_sha").fold.nunique().max() == 1
    return items


def task_balanced_weights(train):
    per_item = train.groupby(GROUP).item.transform("size")
    item_counts = train.drop_duplicates(GROUP).groupby("task").size()
    assert set(item_counts.index) == set(TASKS)
    w = (1 / (len(TASKS) * per_item * train.task.map(item_counts))).to_numpy()
    assert np.isclose(w.sum(), 1)
    return w


def best_column(scores):
    # Options are already ordered by |weight|, then their released grid index.
    return np.round(scores, 12).argmax(axis=-1)


def fit_options(hits, w):
    layers = np.arange(hits.shape[0])
    shared = int(best_column(hits.any(axis=0) @ w))
    common = np.full(len(layers), shared)
    independent = best_column(np.einsum("lcn,n->lc", hits, w))
    joint = common.copy()
    coverage = hits[layers, joint].sum(axis=0)
    while True:
        changed = False
        for layer in layers:
            prev = joint[layer]
            coverage -= hits[layer, prev]
            # Only an example missed by every other layer can change union recall.
            choice = int(best_column(hits[layer] @ (w * (coverage == 0))))
            coverage += hits[layer, choice]
            joint[layer] = choice
            changed |= choice != prev
        if not changed:
            break
    assert (coverage > 0) @ w + 1e-10 >= hits[layers, common].any(axis=0) @ w
    return {"shared": common, "per_layer": independent, "joint_per_layer": joint}


def fit(cube, configs, pairs, train_mask, k):
    assert configs.iloc[0].family == "J++" and configs.iloc[0].scalar == 0
    layers = np.arange(cube.shape[0])
    w = task_balanced_weights(pairs.loc[train_mask])
    fit_hits = cube[:, :, train_mask] <= k
    baseline = float(fit_hits[:, 0].any(axis=0) @ w)
    zeros = np.zeros(len(layers), dtype=int)
    answers = {m: ((round(baseline, 12), 0.0), zeros, "J++", 0.0) for m in METHODS}
    for family in FAMILIES:
        for eta, rows in configs[configs.family.eq(family)].groupby(
            "lrp_share", sort=True
        ):
            options = np.array(
                [0] + sorted(rows.index, key=lambda j: (abs(configs.scalar[j]), j))
            )
            scalars = configs.scalar.to_numpy()[options]
            hits = np.ascontiguousarray(fit_hits[:, options, :])
            for method, choices in fit_options(hits, w).items():
                score = float(hits[layers, choices].any(axis=0) @ w)
                key = (round(score, 12), -float(np.abs(scalars[choices]).sum()))
                if key > answers[method][0]:
                    answers[method] = (key, options[choices], family, float(eta))
    return answers


def summarize(scores):
    summaries = []
    for (regime, k), group in scores.groupby(["regime", "k"]):
        wide = group.pivot(index=GROUP, columns="method", values="hit").loc[
            :, list(METHODS)
        ]
        assert wide.notna().all().all()
        rng = np.random.default_rng(SEED)
        macros, draws = [], []
        for task, block in wide.groupby(level="task"):
            values = block.to_numpy()
            macros.append(values.mean(0))
            boot = values[rng.integers(len(block), size=(10000, len(block)))].mean(1)
            draws.append(boot)
            summaries.extend(summary_rows(regime, k, task, macros[-1], boot))
        summaries.extend(
            summary_rows(
                regime, k, "macro", np.mean(macros, axis=0), np.mean(draws, axis=0)
            )
        )
    return pd.DataFrame(summaries)


def summary_rows(regime, k, task, means, draws):
    for i, method in enumerate(METHODS):
        row = dict(
            regime=regime, k=k, task=task, method=method, recall_pct=100 * means[i]
        )
        for j, ref in enumerate(("J++", "shared")):
            delta = 100 * (draws[:, i] - draws[:, j])
            lo, hi = np.quantile(delta, [0.025, 0.975])
            row.update(
                {
                    f"delta_vs_{ref}_pp": 100 * (means[i] - means[j]),
                    f"lo_vs_{ref}": lo,
                    f"hi_vs_{ref}": hi,
                }
            )
        yield row


def run(archive, prompts, dest):
    dest.mkdir(parents=True, exist_ok=True)
    spec = json.loads((archive / "summary.json").read_text())
    configs = pd.read_csv(archive / "scalar-curves.csv")
    pairs = pd.read_csv(archive / "targets.csv", keep_default_na=False)
    assert not pairs.duplicated(["split", *GROUP, "intermediate"]).any()
    items = folds_for(
        pairs[["split", *GROUP]].drop_duplicates().reset_index(drop=True), prompts
    )
    items.to_csv(dest / "folds.csv", index=False)
    pairs = pairs.merge(items, on=["split", *GROUP], validate="many_to_one", sort=False)
    layers = np.arange(spec["source_layers"])
    cube = np.stack([np.load(archive / f"ranks-L{i:02d}.npz")["ranks"] for i in layers])
    assert cube.shape == (len(layers), 251, len(pairs))
    assert cube.min() >= 1 and cube.max() <= 11
    scores, learned = [], []
    n_eval = items.split.eq("eval").sum()
    for k in (5, 10):
        config = configs.loc[
            configs.k.eq(k), ["family", "lrp_share", "scalar"]
        ].reset_index(drop=True)
        official = pairs.fold.eq(-1).to_numpy()
        runs = [("original", -1, official, ~official)]
        for fold in range(5):
            test = pairs.fold.eq(fold).to_numpy()
            runs.append(("larger_crossfit", fold, ~test, test))
        for regime, fold, train, test in runs:
            assert not (train & test).any() and train.any() and test.any()
            fit_n = len(pairs.loc[train, GROUP].drop_duplicates())
            result = fit(cube, config, pairs, train, k)
            for method, (criterion, path, family, eta) in result.items():
                h = (cube[layers, path][:, test] <= k).any(0)
                by_item = (
                    pairs.loc[test, GROUP]
                    .assign(hit=h)
                    .groupby(GROUP, as_index=False)
                    .hit.mean()
                )
                scores.append(
                    by_item.assign(
                        regime=regime, fold=fold, k=k, method=method, train_items=fit_n
                    )
                )
                learned.append(
                    dict(
                        regime=regime,
                        fold=fold,
                        k=k,
                        method=method,
                        fit_items=fit_n,
                        fit_macro_pct=criterion[0] * 100,
                        family=family,
                        lrp_share=eta,
                        weights=config.scalar.to_numpy()[path].tolist(),
                    )
                )
    scored = pd.concat(scores, ignore_index=True)
    counts = scored.groupby(["regime", "k", "method"]).size()
    assert (
        counts.eq(n_eval).all()
        and not scored.duplicated(["regime", "k", "method", *GROUP]).any()
    )
    report = summarize(scored)
    for k in (5, 10):
        baseline = report.query("method=='J++' and task=='macro' and k==@k").recall_pct
        assert np.allclose(
            baseline, spec["fit_selected"][str(k)]["baseline"], atol=1e-7
        )
    scored.to_csv(dest / "held-out-items.csv", index=False)
    (dest / "fitted-weights.json").write_text(json.dumps(learned, indent=2) + "\n")
    report.to_csv(dest / "recall.csv", index=False)
    print(
        report.query("task=='macro'")[
            ["regime", "k", "method", "recall_pct", "delta_vs_J++_pp"]
        ].to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("archive", "prompts", "dest"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    run(a.archive, a.prompts, a.dest)
