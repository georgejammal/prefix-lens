"""Split-safe selection. No labels are used during inference or to pick a prompt's vectors."""

import numpy as np
from review import Study, CONTROL, RAW


def dev_scores(s):
    # Sparse dev tasks (e.g. one Gemma poetry prompt) should not dominate selection.
    # Give each prompt weight proportional to 1 / sqrt(task size).
    assert s.split == "dev"
    sizes = {task: (s.tasks == task).sum() for task in set(s.tasks)}
    weights = (
        np.array([1 / np.sqrt(sizes[t]) for t in s.tasks])[s.index] / s.counts[s.index]
    )
    weights = weights / weights.sum()
    # Credit robust hits across two nonoverlapping halves as well as full depth.
    # Score every stream both alone and as an addition to the current-state control.
    r = s.R
    j = s.k[CONTROL]
    base = (r[j].min(0) <= 10)[None, :]
    top = r.min(1) <= 10
    halves = 0.5 * ((r[:, ::2].min(1) <= 10).astype(float) + (r[:, 1::2].min(1) <= 10))
    stable = 0.7 * top + 0.3 * halves
    return stable @ weights, (stable * (~base)) @ weights, weights


def shortlist(s):
    unit, extra, _ = dev_scores(s)
    # Reserve one source from each physical family, then add leading distinct alternatives.
    families = [
        ["att", "self", "content", "past", "excess", "uniform_diff", "deficit"],
        ["peak", "aligned", "anti", "span", "respool", "memory", "successor"],
        [
            "strong",
            "focus",
            "support",
            "oppose",
            "specific",
            "focusQ",
            "strongQ",
            "supportQ",
            "specificQ",
            "opposeQ",
        ],
        [
            "active8",
            "active128",
            "novel8",
            "novel128",
            "pos8",
            "pos128",
            "neg8",
            "neg128",
            "up8",
            "up128",
            "novel",
            "up",
        ],
        ["ff", "catch", "effect", "response", "update"],
    ]
    values = {}
    for name in sum(families, []):
        ks = [
            s.k[f"{basis}/{op}/{name}"]
            for basis in ["raw", "map"]
            for op in ["only", "join"]
        ]
        values[name] = float(max((0.35 * unit + extra)[ks]))
    selected = [max(f, key=values.get) for f in families]
    for name in sorted(values, key=values.get, reverse=True):
        if name not in selected:
            selected.append(name)
        if len(selected) == 9:
            break
    return selected


def freeze(s):
    unit, extra, weights = dev_scores(s)
    control = s.k[CONTROL]
    # Prioritize the largest stable increment over J++ / J-Lens. Use standalone value for ties.
    choose = lambda choices, source: max(
        choices, key=lambda j: (source[j], unit[j], -j)
    )
    full = list(range(len(s.names)))
    others = [i for i in full if i != control]
    best = choose(others, extra)
    standalone = choose(others, unit)
    # Independent alternative: start with best standalone stream and cover its misses.
    miss = s.R[standalone].min(0) > 10
    other = choose(
        [i for i in full if i != standalone], (s.R.min(1) <= 10) @ (weights * miss)
    )
    arms = {
        "control": [CONTROL],
        "logit": [RAW],
        "control_both": [CONTROL, RAW],
        "control_adjacent": [CONTROL, "map/difference/extrapolate"],
        "primary": [CONTROL, s.names[best]],
        "addition_only": [s.names[best]],
        "standalone": [s.names[standalone]],
        "free_pair": [s.names[standalone], s.names[other]],
    }
    # Predeclare diagnostics before opening held-out ranks.
    groups = {
        "head": lambda p: (
            p[-1].rstrip("Q") in ("focus", "strong", "support", "oppose", "specific")
        ),
        "mlp": lambda p: (
            p[-1]
            in (
                "up8",
                "up128",
                "novel8",
                "novel128",
                "active8",
                "active128",
                "pos8",
                "pos128",
                "neg8",
                "neg128",
                "novel",
                "up",
            )
        ),
        "causal_difference": lambda p: p[-1] in ("catch", "effect", "response"),
        "ngrams": lambda p: (
            p[1] in ("local_ngram", "backoff", "analogy", "continuation")
        ),
        "recurrent": lambda p: (
            p[1]
            in (
                "gated",
                "ema",
                "innovation",
                "fast",
                "fast_ff",
                "fast_reverse",
                "fast_delta",
            )
        ),
        "decomposition": lambda p: (
            p[1]
            in ("difference", "spectral", "cross_error", "predicted", "state_error")
        ),
        "context": lambda p: (
            p[-1]
            in ("respool", "span", "memory", "successor", "peak", "aligned", "anti")
        ),
        "component_only": lambda p: p[1] == "only" and p[2] != "state",
        "contextual_mix": lambda p: (
            p[1] in ("committee", "blend", "balanced", "transport", "supportQ")
        ),
    }
    for label, fn in groups.items():
        ix = choose([j for j in others if fn(s.names[j].split("/"))], extra)
        arms[label] = [CONTROL, s.names[ix]]
    # Fixed cross-model controls independent of development results.
    for src in [
        "only/specificQ",
        "only/neg8",
        "join/neg8",
        "only/update",
        "join/content",
        "join/span",
        "join/novel128",
        "join/supportQ",
        "only/ff",
        "gated/respool",
        "only/att",
        "only/memory",
        "join/peak",
    ]:
        arms[src] = [CONTROL, "map/" + src]
    assert all(len(v) <= 2 and len(set(v)) == len(v) for v in arms.values())
    return arms
