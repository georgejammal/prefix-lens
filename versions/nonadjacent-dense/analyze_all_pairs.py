"""Summarize all-pairs J++ scores, with paired intervals and new-target layer attribution."""

import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[2] / "outputs"
DEST = OUT / "All-nonadjacent-J++"
KEYS = ["task", "item", "intermediate"]
CUTS = (5, 10, 20)
COMPARISONS = [("path5", "all5"), ("path_dense", "expanded_dense")]


def summarize(model):
    d = DEST / "raw" / model
    meta = json.loads((d / "completed.json").read_text())
    base = OUT / "Recall-at-20/nonadjacent" / model / "J++"
    original = base / "original" / "targets.csv"
    assert hashlib.sha256(original.read_bytes()).hexdigest() == meta["anchor_sha256"]
    assert all(not any(v.values()) for v in meta["replay_disagreements"].values())
    t = pd.read_csv(original, keep_default_na=False)
    dense_n = 1000 if model == "qwen" else 100
    dense = pd.read_csv(
        base / ("N1000" if model == "qwen" else "original") / "targets.csv",
        keep_default_na=False,
    )
    assert t[KEYS].equals(dense[KEYS]) and not t.duplicated(KEYS).any()
    L = meta["layers"]
    old = {tuple(sorted(x)) for x in meta["path"]}
    planned = [
        v for v in combinations(range(L), 2) if v[1] - v[0] >= 2 and v not in old
    ]
    assert len(old) == L - 1 and len(planned) == meta["new_pairs"]
    assert meta["fractions"] == [[i, 6] for i in range(1, 6)]
    files = sorted(d.glob("group-*.npz"))
    assert [v.name for v in files] == [
        f"group-{i:04d}.npz" for i in range(0, len(planned), 32)
    ]
    pieces = []
    for i, p in enumerate(files):
        with np.load(p, allow_pickle=False) as z:
            assert z["anchor_sha256"].item() == meta["anchor_sha256"]
            assert np.array_equal(z["edges"], planned[i * 32 : (i + 1) * 32])
            ranks = z["ranks"]
            assert (
                ranks.shape == (len(z["edges"]), 5, len(t)) and ranks.dtype == np.uint8
            )
            assert ranks.min() >= 1 and ranks.max() <= 21
            pieces.append(ranks)
    cube = np.concatenate(pieces)
    pairbest = cube.min(axis=1)
    newbest = pairbest.min(axis=0)
    pairs = np.array(planned)
    gaps = pairs[:, 1] - pairs[:, 0]
    output = t[KEYS].copy()
    scores = dict(
        real=t.best_rank_capped_21_N0.to_numpy(),
        path5=t.best_rank_capped_21_N5.to_numpy(),
        path_dense=dense[f"best_rank_capped_21_N{dense_n}"].to_numpy(),
    )
    scores["all5"] = np.minimum(scores["path5"], newbest)
    scores["expanded_dense"] = np.minimum(scores["path_dense"], newbest)
    positions = dict(
        real=L,
        path5=L + 5 * (L - 1),
        path_dense=L + dense_n * (L - 1),
        all5=L + 5 * (len(old) + len(planned)),
        expanded_dense=L + dense_n * (L - 1) + 5 * len(planned),
    )
    metrics = []
    changes = []
    target_rows = []
    gap_rows = []
    supports = []
    rng = np.random.default_rng(0)
    task_names = sorted(t.task.unique())
    # Reuse the same stratified prompt draws for every paired comparison on this model.
    weights = {}
    for task in task_names:
        size = t.loc[t.task == task, "item"].nunique()
        weights[task] = rng.multinomial(size, np.ones(size) / size, size=20000) / size
    for name, best in scores.items():
        output[name + "_rank_capped_21"] = best
        for k in CUTS:
            hits = t[KEYS].assign(hit=best <= k)
            by_task = (
                hits.groupby(["task", "item"]).hit.mean().groupby("task").mean() * 100
            )
            for task, score in {"macro": by_task.mean(), **by_task.to_dict()}.items():
                subset = hits if task == "macro" else hits[hits.task == task]
                metrics.append(
                    dict(
                        model=model,
                        grid=name,
                        positions=positions[name],
                        cutoff=k,
                        task=task,
                        recall_pct=score,
                        hits=int(subset.hit.sum()),
                        targets=len(subset),
                    )
                )
    for before, after in COMPARISONS:
        for k in CUTS:
            gain = (scores[before] > k) & (scores[after] <= k)
            assert np.all(scores[after] <= scores[before])
            hits = t[KEYS].assign(gain=gain)
            items = hits.groupby(["task", "item"]).gain.mean()
            point = items.groupby("task").mean().mean() * 100
            draws = (
                np.mean(
                    [weights[task] @ items.loc[task].to_numpy() for task in task_names],
                    axis=0,
                )
                * 100
            )
            lo, hi = np.quantile(draws, [0.025, 0.975])
            changes.append(
                dict(
                    model=model,
                    before=before,
                    after=after,
                    cutoff=k,
                    gain_pp=point,
                    lo95_pp=lo,
                    hi95_pp=hi,
                    new_targets=int(gain.sum()),
                    new_items=int((items > 0).sum()),
                )
            )
            for u in np.flatnonzero(gain):
                best = int(newbest[u])
                valid = np.flatnonzero(pairbest[:, u] <= k)
                bidx = np.flatnonzero(pairbest[:, u] == best)
                e = int(bidx[0])
                row = dict(
                    model=model, comparison=after, cutoff=k, **t.loc[u, KEYS].to_dict()
                )
                target_rows.append(
                    dict(
                        **row,
                        before_rank_capped_21=int(scores[before][u]),
                        new_rank=best,
                        lower_layer=pairs[e, 0],
                        upper_layer=pairs[e, 1],
                        gap=gaps[e],
                        upper_layer_sixths=int(np.flatnonzero(cube[e, :, u] == best)[0])
                        + 1,
                        pairs_tied_at_best=len(bidx),
                        supporting_pairs=len(valid),
                    )
                )
                for j in valid:
                    fractions = ",".join(
                        str(x + 1) for x in np.flatnonzero(cube[j, :, u] <= k)
                    )
                    supports.append(
                        dict(
                            **row,
                            lower_layer=pairs[j, 0],
                            upper_layer=pairs[j, 1],
                            gap=gaps[j],
                            pair_best_rank=int(pairbest[j, u]),
                            hit_sixths=fractions,
                        )
                    )
            for g in np.unique(gaps):
                mask = gaps == g
                recovered = pairbest[mask][:, gain] <= k
                gap_rows.append(
                    dict(
                        model=model,
                        comparison=after,
                        cutoff=k,
                        gap=g,
                        tested_pairs=int(mask.sum()),
                        distinct_new_targets=int(recovered.any(axis=0).sum()),
                        pair_target_hits=int(recovered.sum()),
                        new_target_hits_per_pair=float(recovered.sum() / mask.sum()),
                    )
                )
    return metrics, changes, target_rows, gap_rows, supports, output.assign(model=model)


def main():
    parts = [summarize(m) for m in ("qwen", "olmo")]
    for col, name in enumerate(
        ["scores", "paired-gains", "new-targets", "layer-gaps", "supporting-pairs"]
    ):
        pd.DataFrame([row for part in parts for row in part[col]]).to_csv(
            DEST / (name + ".csv"), index=False
        )
    pd.concat([p[5] for p in parts]).to_csv(DEST / "target-ranks.csv", index=False)
    scores = pd.read_csv(DEST / "scores.csv")
    changes = pd.read_csv(DEST / "paired-gains.csv")
    print(
        scores.query("task=='macro'")
        .pivot(index=["model", "grid"], columns="cutoff", values="recall_pct")
        .round(2)
    )
    print(changes.query("cutoff==20").round(2).to_string(index=False))


if __name__ == "__main__":
    main()
