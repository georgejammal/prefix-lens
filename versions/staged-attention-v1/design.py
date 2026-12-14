"""Predeclared exploration with fit-only feedback, independent for each model/lens/depth."""

import random
from collections import defaultdict
from dataclasses import asdict, dataclass, replace

import numpy as np

CELLS = ("jpp-seven", "jpp-full", "logit-seven", "logit-full")
BATCHES = (24, 48, 64, 80)
BUDGETS = (7, 20, 50, 100)
TAUS = (
    0.0005,
    0.001,
    0.002,
    0.004,
    0.008,
    0.0125,
    0.02,
    0.035,
    0.05,
    0.075,
    0.1,
    0.15,
    0.25,
    0.4,
    0.7,
    1.0,
    2.0,
)
SHARES = (0.15, 0.25, 0.35, 0.5, 0.65, 0.75, 0.85, 1.0)
ROUTES = ("layer", "time", "cross", "past", "joint", "lower", "upper", "forward")
METRICS = ("cos", "center", "novel", "split")
POOLS = ("softmax", "top2", "top8", "sparsemax", "by_token", "by_layer")
BIASES = ("none", "recent", "distant", "mid_depth")


@dataclass(frozen=True)
class Recipe:
    route: str
    metric: str = "cos"
    pool: str = "softmax"
    tau: float = 0.05
    share: float = 0.5
    bias: str = "none"
    background: float = 0.0

    def obj(self):
        return asdict(self)


def initial():
    configs = [Recipe(r) for r in ROUTES]
    configs += [Recipe(r, "center") for r in ROUTES]
    configs += [
        Recipe(r, "cos", p, t, a)
        for r, p, t, a in (
            ("past", "top2", 0.008, 0.5),
            ("past", "by_token", 0.15, 0.75),
            ("cross", "top8", 0.02, 0.65),
            ("time", "sparsemax", 0.25, 0.5),
            ("forward", "by_layer", 0.1, 0.75),
            ("upper", "top2", 0.0125, 0.35),
            ("lower", "by_token", 0.035, 0.65),
            ("joint", "sparsemax", 0.4, 0.5),
        )
    ]
    assert len(set(configs)) == BATCHES[0]
    return configs


def prioritize(rows):
    # Use the same macro benchmark weights for each budget. Deterministic tie breaks.
    return sorted(
        rows, key=lambda x: (-x["objective"], -x["r7"], -x["distinct"], x["id"])
    )


def propose(stage, rows):
    if stage == 0:
        assert not rows
        return initial()
    assert len(rows) == sum(BATCHES[:stage])
    ranked = prioritize(rows)
    recipes = [Recipe(**r["recipe"]) for r in ranked]
    leaders = {}
    for cfg in recipes:
        leaders.setdefault(cfg.route, cfg)
    assert set(leaders) == set(ROUTES)
    best = recipes[:8]
    rng = random.Random(419 + stage)
    taken = set(recipes)
    batch = []

    def add(cfg):
        if cfg.pool == "mean":
            # Uniform attention ignores the similarity, temperature and bias.
            cfg = replace(cfg, metric="cos", tau=1.0, bias="none")
        if cfg.route in ("time", "layer", "upper") and cfg.pool in (
            "by_token",
            "by_layer",
        ):
            cfg = replace(cfg, pool="softmax")
        # A depth bias is constant for time-only masks. Recency is constant at a single token.
        if cfg.route == "time" and cfg.bias == "mid_depth":
            cfg = replace(cfg, bias="none")
        if cfg.route in ("layer", "upper") and cfg.bias in ("recent", "distant"):
            cfg = replace(cfg, bias="none")
        if len(batch) < BATCHES[stage] and cfg not in taken:
            batch.append(cfg)
            taken.add(cfg)

    if stage == 1:
        # Widen temperature and relative contribution around the strongest pilot designs.
        # A separate earlier fit-only analysis favored high temperatures on OLMo.
        for route in ("past", "cross", "upper", "forward"):
            add(Recipe(route, tau=1.0))
            add(Recipe(route, pool="mean", tau=1.0))
        for t in TAUS:
            add(replace(best[0], tau=t))
        for leader in best[:3]:
            for share in SHARES:
                add(replace(leader, share=share))
        for r in ROUTES:
            add(replace(leaders[r], tau=0.002, share=0.75))
    elif stage == 2:
        # Preserve a winner in each direction, challenge its normalization and similarity.
        for r in ROUTES:
            add(replace(leaders[r], background=0.45))
        for p in POOLS:
            for r in ROUTES:
                add(replace(leaders[r], pool=p))
        for metric in METRICS:
            for leader in best[:4]:
                add(replace(leader, metric=metric))
    else:
        # A plateau or repetitive predictions redirects part of the last budget to
        # subtracting the mean eligible context and spreading attention by token.
        previous = max(x["objective"] for x in rows if x["stage"] < 3)
        stalled = (
            ranked[0]["objective"] - previous < 0.01 or ranked[0]["distinct"] < 15.0
        )
        if stalled:
            for leader in best:
                for gamma in (0.45, 0.9):
                    add(replace(leader, background=gamma, share=0.65))
                add(replace(leader, pool="by_token", route="forward", background=0.45))
        else:
            for leader in best:
                for delta in (-0.075, 0.075):
                    add(
                        replace(
                            leader,
                            share=round(min(1.0, max(0.05, leader.share + delta)), 5),
                        )
                    )
        # Refine local scales. Penalize or reward distant evidence as a separate axis.
        for leader in best[:6]:
            for b in BIASES:
                add(replace(leader, bias=b))
            for factor in (0.7, 1.4):
                add(replace(leader, tau=round(leader.tau * factor, 7)))
        # Transfer the best fit settings across directions.
        for r in ROUTES:
            for leader in best[:3]:
                add(replace(leader, route=r))
    while len(batch) < BATCHES[stage]:
        parent = rng.choice(best + list(leaders.values()))
        if rng.random() < 0.25:
            add(
                Recipe(
                    rng.choice(ROUTES),
                    rng.choice(METRICS),
                    rng.choice(POOLS),
                    rng.choice(TAUS),
                    rng.choice(SHARES),
                    rng.choice(BIASES),
                )
            )
        else:
            add(
                replace(
                    parent,
                    tau=rng.choice(TAUS),
                    share=rng.choice(SHARES),
                    pool=rng.choice(POOLS) if stage >= 2 else parent.pool,
                    bias=rng.choice(BIASES) if stage == 3 else parent.bias,
                )
            )
    return batch


def fit_weights(meta):
    prompts = defaultdict(set)
    for task, item, _ in meta:
        prompts[task].add(item)
    w = np.array([1.0 / (len(prompts) * len(prompts[task]) * n) for task, _, n in meta])
    assert np.isclose(w.sum(), 1.0)
    return w


def grade_stage(configs, first, distinct, weights, stage):
    """first holds the one-based earliest hit list, or 0 if absent in the first 20."""
    result = []
    for j, c in enumerate(configs):
        score = [
            float(weights @ ((first[:, j] > 0) & (first[:, j] <= b)))
            for b in BUDGETS[:2]
        ]
        result.append(
            {
                "id": sum(BATCHES[:stage]) + j,
                "stage": stage + 1,
                "recipe": c.obj(),
                "r7": score[0],
                "r20": score[1],
                "objective": 0.5 * sum(score),
                "distinct": float(distinct[:, j].mean()),
            }
        )
    return result


def promote(rows):
    """Freeze a champion plus matched source ablations and separate directional leaders."""
    ordered = prioritize(rows)
    winner = Recipe(**ordered[0]["recipe"])
    result = {"winner": winner, "uniform_pairs": Recipe("uniform_pairs")}
    result["matched_mean"] = replace(
        winner, pool="mean", metric="cos", tau=1.0, bias="none"
    )
    result["past_mean"] = Recipe("past", pool="mean", tau=1.0)
    result["past_tau1"] = Recipe("past", tau=1.0)
    result["past_tau005"] = Recipe("past", tau=0.05)
    for r in ROUTES:
        result["matched_" + r] = replace(winner, route=r)
        result["best_" + r] = Recipe(
            **next(x["recipe"] for x in ordered if x["recipe"]["route"] == r)
        )
    return result
