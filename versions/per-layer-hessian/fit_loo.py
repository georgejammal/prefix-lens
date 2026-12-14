"""Leave one prompt, with all its intermediate labels, out of every Hessian fit."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fit_layer_weights import GROUP, METHODS, fit, folds_for, summarize


# Select either a shared correction or a different correction at each layer. Exclude
# every target from the test prompt when fitting a fold.


def run(archive, prompts, destination):
    destination.mkdir(exist_ok=True, parents=True)
    meta = json.loads((archive / "summary.json").read_text())
    configs = pd.read_csv(archive / "scalar-curves.csv")
    pairs = pd.read_csv(archive / "targets.csv", keep_default_na=False)
    items = folds_for(
        pairs[["split", *GROUP]].drop_duplicates().reset_index(drop=True), prompts
    )
    items = items.drop(columns="fold").rename_axis("item_id").reset_index()
    pairs = pairs.merge(items, on=["split", *GROUP], validate="many_to_one", sort=False)
    owners = pairs.item_id.to_numpy()
    assert not pairs.duplicated([*GROUP, "intermediate"]).any()
    layers = np.arange(meta["source_layers"])
    cube = np.stack([np.load(archive / f"ranks-L{i:02d}.npz")["ranks"] for i in layers])
    assert (
        cube.shape == (len(layers), 251, len(pairs))
        and cube.min() >= 1
        and cube.max() <= 11
    )
    items.to_csv(destination / "items.csv", index=False)
    duplicate_groups = [
        g.item_id.tolist() for _, g in items.groupby("prefix_sha") if len(g) > 1
    ]
    exact_groups = [[i] for i in items.item_id]
    scores = []
    temporary = destination / "weights.tmp.gz"
    with gzip.open(temporary, "wt", compresslevel=5) as trace:
        for k in (5, 10):
            cfg = configs.loc[
                configs.k.eq(k), ["family", "lrp_share", "scalar"]
            ].reset_index(drop=True)
            for group in exact_groups + duplicate_groups:
                mask = np.isin(owners, group)
                train = ~mask
                assert len(np.unique(owners[train])) == len(items) - len(group)
                result = fit(cube, cfg, pairs, train, k)
                variant = "loo" if len(group) == 1 else "duplicate_prefix_refit"
                for method, (criterion, path, family, eta) in result.items():
                    hits = (cube[layers, path][:, mask] <= k).any(axis=0)
                    for item in group:
                        chosen = hits[owners[mask] == item]
                        scores.append(
                            dict(
                                regime=variant,
                                k=k,
                                method=method,
                                item_id=item,
                                train_items=len(items) - len(group),
                                hit=float(chosen.mean()),
                            )
                        )
                    if method != "J++":
                        trace.write(
                            json.dumps(
                                dict(
                                    k=k,
                                    method=method,
                                    test_ids=group,
                                    fit_macro=criterion[0],
                                    family=family,
                                    lrp_share=eta,
                                    config_indices=path.tolist(),
                                    scalars=cfg.scalar.to_numpy()[path].tolist(),
                                ),
                                separators=(",", ":"),
                            )
                            + "\n"
                        )
                if len(group) == 1 and (
                    (group[0] + 1) % 100 == 0 or group[0] + 1 == len(items)
                ):
                    print(f"recall@{k}: {group[0] + 1}/{len(items)} folds", flush=True)
    temporary.replace(destination / "fitted-weights.jsonl.gz")
    raw = pd.DataFrame(scores).merge(
        items, on="item_id", validate="many_to_one", sort=False
    )
    exact = raw[raw.regime.eq("loo")].copy()
    # Reuse the exact fit whenever the test prefix belongs to only one prompt.
    duplicate_ids = {i for group in duplicate_groups for i in group}
    grouped = pd.concat(
        [
            exact[~exact.item_id.isin(duplicate_ids)],
            raw[raw.regime.eq("duplicate_prefix_refit")],
        ]
    )
    grouped = grouped.assign(regime="prefix_loo")
    scored = pd.concat([exact, grouped], ignore_index=True)
    assert not scored.duplicated(["regime", "k", "method", "item_id"]).any()
    assert scored.groupby(["regime", "k", "method"]).size().eq(len(items)).all()
    assert scored.query("regime=='loo'").train_items.eq(len(items) - 1).all()
    scored.to_csv(destination / "predictions.csv.gz", index=False)
    report = pd.concat(
        [
            summarize(scored[scored.split.eq("eval")]).assign(cohort="official_eval"),
            summarize(scored).assign(cohort="full_hessian_loo"),
        ],
        ignore_index=True,
    )
    for k in (5, 10):
        baseline = report[
            (report.k == k)
            & (report.task == "macro")
            & (report.method == "J++")
            & (report.cohort == "official_eval")
        ]
        assert np.allclose(
            baseline.recall_pct, meta["fit_selected"][str(k)]["baseline"]
        )
    report.to_csv(destination / "recall.csv", index=False)
    main = report.query("regime=='loo' and cohort=='official_eval' and task=='macro'")
    print(
        main[["k", "method", "recall_pct", "delta_vs_J++_pp", "lo_vs_J++", "hi_vs_J++"]]
        .round(3)
        .to_string(index=False)
    )
    (destination / "completed.json").write_text(
        json.dumps(
            dict(
                items=len(items),
                folds=len(exact_groups),
                original_evaluation=int(items.split.eq("eval").sum()),
                duplicate_prefix_refits=len(duplicate_groups),
                methods=list(METHODS),
            )
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for field in ("archive", "prompts", "destination"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    run(args.archive, args.prompts, args.destination)
