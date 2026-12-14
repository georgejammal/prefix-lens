"""Compare the all-pairs five- and ten-point J++ grids on paired targets."""

import hashlib
import json
from itertools import combinations

import numpy as np
import pandas as pd
from analyze_all_pairs import CUTS, DEST, KEYS, OUT

RESULTS = DEST / "ten-points"
NAMES = {"qwen": "Qwen3.6-27B", "olmo": "OLMo-3-7B-Instruct"}


def read_grid_ranks(model, directory, points):
    manifest = json.loads((directory / "completed.json").read_text())
    original = OUT / "Recall-at-20/nonadjacent" / model / "J++/original/targets.csv"
    assert (
        hashlib.sha256(original.read_bytes()).hexdigest() == manifest["anchor_sha256"]
    )
    assert manifest["fractions"] == [[i, points + 1] for i in range(1, points + 1)]
    assert all(
        count == 0
        for cutoffs in manifest["replay_disagreements"].values()
        for count in cutoffs.values()
    )
    targets = pd.read_csv(original, keep_default_na=False)
    five = (
        pd.read_csv(DEST / "target-ranks.csv", keep_default_na=False)
        .query("model==@model")
        .reset_index(drop=True)
    )
    assert targets[KEYS].equals(five[KEYS]) and not targets.duplicated(KEYS).any()
    assert np.array_equal(targets.best_rank_capped_21_N0, five.real_rank_capped_21)
    layers = manifest["layers"]
    pairs = [(a, b) for a, b in combinations(range(layers), 2) if b - a >= 2]
    assert len(pairs) == manifest["scored_pairs"] == (1891 if model == "qwen" else 435)
    assert (
        len(targets) == manifest["targets"]
        and len(targets[["task", "item"]].drop_duplicates()) == manifest["items"]
    )
    result = targets[KEYS].copy()
    result["five"] = five.all5_rank_capped_21
    best = targets.best_rank_capped_21_N0.to_numpy(copy=True)
    pair_idx = np.full(len(best), -1, dtype=int)
    numerator = np.zeros(len(best), dtype=int)
    files = sorted(directory.glob("group-*.npz"))
    assert [p.name for p in files] == [
        f"group-{i:04}.npz" for i in range(0, len(pairs), 32)
    ]
    for i, file in enumerate(files):
        start = 32 * i
        edges = pairs[start : start + 32]
        with np.load(file, allow_pickle=False) as z:
            assert (
                np.array_equal(z["edges"], edges)
                and z["anchor_sha256"].item() == manifest["anchor_sha256"]
            )
            ranks = z["ranks"]
            assert (
                ranks.shape == (len(edges), points, len(best))
                and ranks.dtype == np.uint8
            )
            assert ranks.min() >= 1 and ranks.max() <= 21
        flat = ranks.reshape(-1, len(best))
        where = np.argmin(flat, axis=0)
        value = flat[where, np.arange(len(best))]
        update = value < best
        best[update] = value[update]
        pair_idx[update] = start + where[update] // points
        numerator[update] = 1 + where[update] % points
    result["rank"] = best
    for col, idx in [("lower_layer", 0), ("upper_layer", 1)]:
        result[col] = [pairs[j][idx] if j >= 0 else None for j in pair_idx]
        result[col] = result[col].astype("Int64")
    result["upper_layer_numerator"] = pd.array(
        [v if v else None for v in numerator], dtype="Int64"
    )
    result.insert(0, "model", model)
    return result, layers, len(pairs)


def ranks_for_model(model):
    result, layers, pairs = read_grid_ranks(model, RESULTS / "raw" / model, 10)
    result = result.rename(
        columns={"rank": "ten", "upper_layer_numerator": "upper_layer_elevenths"}
    )
    result.insert(
        result.columns.get_loc("ten") + 1, "union", np.minimum(result.five, result.ten)
    )
    return result, {
        "five": layers + 5 * pairs,
        "ten": layers + 10 * pairs,
        "union": layers + 15 * pairs,
    }


def summarize(targets, positions, comparisons_to_run=None):
    model = targets.model.iat[0]
    assert targets.model.nunique() == 1
    task_names = sorted(targets.task.unique())
    assert len(task_names) == 5
    rng = np.random.default_rng(0)
    weights = {}
    for t in task_names:
        n = targets.loc[targets.task == t, "item"].nunique()
        weights[t] = rng.multinomial(n, np.full(n, 1 / n), size=20000) / n
    scores = []
    comparisons = []
    changed = []
    grid_pairs = comparisons_to_run or [
        ("five", "ten"),
        ("five", "union"),
        ("ten", "union"),
    ]
    for k in CUTS:
        target_hits = targets.set_index(KEYS)[list(positions)].le(k)
        prompt_hits = target_hits.groupby(level=["task", "item"]).mean()
        table = prompt_hits.groupby(level="task").mean() * 100
        table.loc["macro"] = table.mean()
        for t, row in table.iterrows():
            subset = target_hits if t == "macro" else target_hits.loc[t]
            for grid, score in row.items():
                scores.append(
                    {
                        "model": model,
                        "cutoff": k,
                        "task": t,
                        "grid": grid,
                        "recall_pct": score,
                        "hits": int(subset[grid].sum()),
                        "targets": len(subset),
                        "positions": positions[grid],
                    }
                )
        for a, b in grid_pairs:
            delta = prompt_hits[b] - prompt_hits[a]
            draws = (
                np.mean(
                    [weights[t] @ delta.loc[t].to_numpy() for t in task_names], axis=0
                )
                * 100
            )
            lo, hi = np.quantile(draws, [0.025, 0.975])
            comparisons.append(
                {
                    "model": model,
                    "cutoff": k,
                    "before": a,
                    "after": b,
                    "delta_pp": table.loc["macro", b] - table.loc["macro", a],
                    "lo95_pp": lo,
                    "hi95_pp": hi,
                    "gained_targets": int((target_hits[b] & ~target_hits[a]).sum()),
                    "lost_targets": int((target_hits[a] & ~target_hits[b]).sum()),
                }
            )
            if comparisons_to_run is not None or (a, b) == ("five", "ten"):
                switch = targets.loc[(targets[a] <= k) != (targets[b] <= k)].copy()
                switch["cutoff"] = k
                switch["before"] = a
                switch["after"] = b
                switch["change"] = np.where(
                    switch[b] <= k, f"gained_at_{b}", f"lost_at_{b}"
                )
                changed.append(switch)
    return pd.DataFrame(scores), pd.DataFrame(comparisons), pd.concat(changed)


def render(scores, gains):
    lines = [
        "# Ten interpolation points on every non-adjacent J++ pair",
        "Qwen3.6-27B used all 1,891 eligible pairs on the original 329 held-out prompts (526 targets). OLMo-3-7B-Instruct used 435 pairs on 227 prompts (286 targets). All grids include the real layers. Five points use weights 1/6 through 5/6, and ten use 1/11 through 10/11. Their union has 15 distinct interior weights per pair.",
        "## Held-out macro recall",
        "Recall averages hits over targets within each prompt, prompts within each task and the five tasks equally. A target counts if its best accepted spelling reaches the cutoff at any tested readout position.",
        "| Model | Points per pair | Positions | Recall@5 | Recall@10 | Recall@20 | Top-20 targets |\n|---|---:|---:|---:|---:|---:|---:|",
    ]
    for m, name in NAMES.items():
        for grid, label in [("five", "5"), ("ten", "10"), ("union", "5 + 10")]:
            df = scores.query("model==@m and grid==@grid and task=='macro'").set_index(
                "cutoff"
            )
            lines[-1] += (
                "\n| "
                + " | ".join(
                    [
                        name,
                        label,
                        f"{df.loc[20, 'positions']:,}",
                        *[f"{df.loc[k, 'recall_pct']:.2f}%" for k in CUTS],
                        f"{df.loc[20, 'hits']} / {df.loc[20, 'targets']}",
                    ]
                )
                + " |"
            )
    lines += [
        "## Ten points compared with five",
        "Intervals are paired, pointwise 95% bootstrap intervals, resampling prompts within task (20,000 draws, seed 0). The gain and loss counts compare the same individual labeled targets. This is an exploratory comparison on the existing public cohorts.",
        "| Model | Cutoff | Macro difference (pp) | Paired 95% interval (pp) | Gained targets | Lost targets |\n|---|---:|---:|---:|---:|---:|",
    ]
    for v in gains.query("before=='five' and after=='ten'").itertuples(index=False):
        lines[-1] += (
            f"\n| {NAMES[v.model]} | {v.cutoff} | {v.delta_pp:+.2f} | [{v.lo95_pp:+.2f}, {v.hi95_pp:+.2f}] | {v.gained_targets} | {v.lost_targets} |"
        )
    lines += [
        "## Recall@20 by task",
        "| Model | Task | 5 points | 10 points | Union |\n|---|---|---:|---:|---:|",
    ]
    for (m, t), v in scores.query("task!='macro' and cutoff==20").groupby(
        ["model", "task"], sort=False
    ):
        vals = v.set_index("grid").recall_pct
        lines[-1] += (
            f"\n| {NAMES[m]} | {t} | {vals.five:.2f}% | {vals.ten:.2f}% | {vals.union:.2f}% |"
        )
    lines += [
        "## Validation and target-level results",
        "Each run reproduced the historical real-layer and five-point path hit indicators for every target at all three cutoffs. The analysis checked the target order, original manifest hash, every distinct non-adjacent pair and all ten rank rows per pair. Target ranks are exact through 20, with 21 denoting any deeper rank. When multiple ten-point positions attain the same best rank, the target file records the first improving position in pair and fraction order. An empty position means a real layer already attained that rank.",
        "[Per-task scores](scores.csv) · [Paired comparisons](paired-gains.csv) · [Targets gained and lost](changed-targets.csv) · [All target ranks](target-ranks.csv) · [Five-point study](../results.md) · [Scorer](../../../work/nonadjacent-dense/all_pairs.py) · [Analysis](../../../work/nonadjacent-dense/analyze_ten_points.py)",
    ]
    (RESULTS / "results.md").write_text("\n\n".join(lines) + "\n")


if __name__ == "__main__":
    values = [ranks_for_model(m) for m in NAMES]
    parts = [summarize(t, positions) for t, positions in values]
    scores, gains, changed = [
        pd.concat(frames, ignore_index=True) for frames in zip(*parts)
    ]
    for name, f in [
        ("scores", scores),
        ("paired-gains", gains),
        ("changed-targets", changed),
        ("target-ranks", pd.concat([t for t, _ in values])),
    ]:
        f.to_csv(RESULTS / (name + ".csv"), index=False)
    render(scores, gains)
    print(
        scores.query("task=='macro'")
        .pivot(index=["model", "grid"], columns="cutoff", values="recall_pct")
        .round(2)
    )
    print(
        gains.query("before=='five' and after=='ten'").round(2).to_string(index=False)
    )
