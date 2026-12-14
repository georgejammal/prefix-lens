"""Qwen-only, offline comparison of selectors on identical candidate pools.

Each recipe is a list of (layer, lag) pairs with equal weights. The first
seven rows are raw current-token J++ readouts. Other rows are transported
single states or mixtures. Labels enter only after all orders are frozen.
"""

import json
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from jpp_eval import native_logits, target_ranks
from prefix_reader import ranked
from proposals import select as maximum_coverage

ANCHORS = 7
BUDGETS = (7, 10, 30, 50, 100)
# Singles include the protected current-token J++ readouts.
ALLOCATIONS = {
    "balanced200": {"single": 56, "layer": 48, "time": 48, "joint": 48},
    "singles250": {"single": 100, "layer": 50, "time": 50, "joint": 50},
}
MAX_POOL = max(sum(a.values()) for a in ALLOCATIONS.values())


@torch.inference_mode()
def farthest_first(vectors, limit, anchors=ANCHORS):
    """Select the candidate least similar to its nearest selected neighbor."""
    if not 1 <= anchors <= limit <= len(vectors):
        raise ValueError("Invalid anchor count or selection budget")
    x = vectors.float()
    length = x.norm(dim=1, keepdim=True)
    if not torch.isfinite(length).all() or (length == 0).any():
        raise ValueError("Cosine distance needs finite, nonzero vectors")
    unit = x / length
    # One small transfer avoids a GPU synchronization on every greedy step.
    sim = (unit @ unit.T).cpu().numpy()
    order = list(range(anchors))
    nearest = sim[:, :anchors].max(axis=1)
    nearest[:anchors] = np.inf
    while len(order) < limit:
        i = int(nearest.argmin())
        order.append(i)
        np.maximum(nearest, sim[:, i], out=nearest)
        nearest[i] = np.inf
    return order


def family(recipe):
    if len(recipe) == 1:
        return "earlier_single" if recipe[0][1] else "current_single"
    layers, lags = zip(*recipe)
    if len(set(lags)) == 1:
        return "layer"
    return "time" if len(set(layers)) == 1 else "joint"


def allocate_pool(recipes, *, allocation, k, lookback, seed):
    """Select indices from a shared, label-free bank in proposal order.

    k='mixed' cycles over sizes 2 through 6 within each family. Missing or
    exhausted sizes yield their slots to other sizes in that family. Never
    duplicate states or recipes, or silently replace one family with another.
    """
    quotas = ALLOCATIONS[allocation]
    if k not in (2, 3, 4, 5, 6, "mixed") or lookback < 0:
        raise ValueError("Invalid mixture size or lookback")
    groups = defaultdict(deque)
    seen = set()
    for i, recipe in enumerate(recipes):
        key = tuple(sorted((int(layer), int(lag)) for layer, lag in recipe))
        if not key or len(set(key)) != len(key) or any(lag < 0 for _, lag in key):
            raise ValueError("Expected distinct states with nonnegative lags")
        if i < ANCHORS and (family(key) != "current_single" or key in seen):
            raise ValueError(
                "The first seven recipes must be distinct current singletons"
            )
        if key in seen or any(lag > lookback for _, lag in key):
            continue
        seen.add(key)
        kind = "single" if len(key) == 1 else family(key)
        groups[kind, len(key)].append(i)
    if len(recipes) < ANCHORS:
        raise ValueError("Missing vanilla J++ anchors")
    rng = np.random.default_rng(seed)
    chosen = []
    for kind, quota in quotas.items():
        sizes = (
            [1]
            if kind == "single"
            else (rng.permutation([2, 3, 4, 5, 6]) if k == "mixed" else [k])
        )
        # Seed the starting order so indivisible remainders do not always
        # favor pairs. Each complete round takes one of each available size.
        bins = deque(groups[kind, size] for size in sizes if groups[kind, size])
        for _ in range(quota):
            if not bins:
                break
            bucket = bins.popleft()
            chosen.append(bucket.popleft())
            if bucket:
                bins.append(bucket)
    return chosen


@torch.inference_mode()
def freeze_pool(model, vectors, recipes, excluded_ids, *, seed):
    """Freeze selections before scoring. Intended for the joint offline audit.

    Coverage needs logits from the whole pool, so decode it once and share
    the result. In isolation uniform and farthest_first need only B rows.
    """
    n = len(vectors)
    if len(recipes) != n or not ANCHORS <= n <= MAX_POOL:
        raise ValueError(f"Expected one recipe per readout and 7 to {MAX_POOL} rows")
    if any(family(r) != "current_single" for r in recipes[:ANCHORS]):
        raise ValueError("The first seven slots must be current singletons")
    limit = min(n, max(BUDGETS))
    perm = np.random.default_rng(seed).permutation(np.arange(ANCHORS, n))
    orders = {
        "uniform": list(range(ANCHORS)) + perm[: limit - ANCHORS].tolist(),
        "diversity": farthest_first(vectors, limit),
    }
    logits = native_logits(model, vectors, excluded_ids)
    # The selector sees exactly ten IDs per row. Evaluation keeps every tie.
    top10 = ranked(
        logits,
        torch.as_tensor(excluded_ids, device=logits.device, dtype=torch.long),
        10,
    )
    orders["coverage"] = maximum_coverage(
        top10, limit=limit, max_candidates=MAX_POOL
    ).tolist()
    frozen = {
        "seed": seed,
        "recipes": recipes,
        "families": list(map(family, recipes)),
        "sizes": list(map(len, recipes)),
        "orders": orders,
        "top10": top10.tolist(),
    }
    return frozen, logits


def save_prompt(stream, frozen, logits, labels, *, task, item, arm, k, lookback):
    """Append one JSONL record. Keep all ranks to replay new cuts offline."""
    ranks = {
        name: target_ranks(logits, forms).tolist() for name, forms in labels.items()
    }
    record = dict(
        model="qwen",
        task=task,
        item=item,
        arm=arm,
        k=k,
        lookback=lookback,
        ranks=ranks,
        **frozen,
    )
    stream.write(json.dumps(record, allow_nan=False) + "\n")


def read_scores(stream):
    """One target per row. Keep exact budgets, never pad a short pool."""
    for line in stream:
        row = json.loads(line)
        keys = {k: row[k] for k in ("task", "item", "arm", "k", "lookback", "seed")}
        for method, order in row["orders"].items():
            for target, ranks in row["ranks"].items():
                ordered = np.asarray(ranks)[order]
                for b in BUDGETS:
                    if b > len(order):
                        continue
                    winner = int(ordered[:b].argmin())
                    yield dict(
                        **keys,
                        target=target,
                        method=method,
                        budget=b,
                        rank=int(ordered[winner]),
                        hit=int(ordered[winner] <= 10),
                        winner=order[winner],
                        family=row["families"][order[winner]],
                        winner_size=len(row["recipes"][order[winner]]),
                        pool_size=len(row["recipes"]),
                    )


def paired_recall(before, after):
    """Compare two filtered configurations. Reject missing or duplicate targets.

    J++ weights targets within prompt, prompts within task, then tasks equally.
    Rescue/loss counts are raw targets, separate from the macro percentages.
    """
    keys = ["task", "item", "target", "seed"]
    paired = pd.merge(
        before[keys + ["hit"]],
        after[keys + ["hit"]],
        on=keys,
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    if paired.empty or not paired["_merge"].eq("both").all():
        raise ValueError("Expected identical nonempty target cohorts and seeds")
    paired["rescued"] = paired.hit_y > paired.hit_x
    paired["lost"] = paired.hit_y < paired.hit_x
    by_prompt = paired.groupby(["task", "item"])[["hit_x", "hit_y"]].mean()
    table = 100 * by_prompt.groupby("task").mean()
    table.columns = ["before_recall10", "after_recall10"]
    table.loc["macro"] = table.mean()
    table["gain_pp"] = table.after_recall10 - table.before_recall10
    counts = paired.groupby("task")[["rescued", "lost"]].sum()
    counts.loc["macro"] = counts.sum()
    return table.join(counts)


def write_comparisons(scores, comparisons, path):
    """Save named before/after contrasts. Each filter identifies one condition.

    Example filters share arm, k, lookback and budget and differ only in
    method. For a feature removal, change only arm and keep the method fixed.
    """
    tables = []
    for name, (left, right) in comparisons.items():

        def pick(condition):
            return scores.loc[
                scores[list(condition)].eq(pd.Series(condition)).all(axis=1)
            ]

        table = paired_recall(pick(left), pick(right)).reset_index()
        table.insert(0, "comparison", name)
        table["before"] = json.dumps(left, sort_keys=True)
        table["after"] = json.dumps(right, sort_keys=True)
        tables.append(table)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(tables, ignore_index=True).to_csv(path, index=False)
