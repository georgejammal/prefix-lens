"""Tiny shared vocab ranker. No feature encodes item, task, answer string or token ID.
Train a regularized listwise linear model on within-prompt candidate comparisons.
"""

import numpy as np
import torch

BASE = [
    "early_max",
    "middle_max",
    "late_max",
    "previous_max",
    "mixed_max",
    "global_max",
    "mean",
    "spread",
    "head_norm",
    "input_norm",
    "input_mean",
    "input_max",
    "input_last",
    "input_attend",
    "output_mean",
    "output_max",
    "output_last",
    "output_attend",
]
SHAPE = [
    "word_length",
    "short",
    "alphabetic",
    "digits",
    "upper",
    "lower",
    "word_boundary",
    "latin",
    "in_prefix",
    "same_start",
    "same_end",
    "last_start",
    "last_end",
]
COLUMNS = BASE + SHAPE
SIZES = {"state": 10, "semantic": len(BASE), "form": len(COLUMNS)}


def dictionary(strings):
    shapes = []
    grp = []
    classes = {}
    starts = {}
    ends = {}
    keys = []
    for j, s in enumerate(strings):
        word = s.strip()
        t = word.casefold()
        valid = bool(t and "\ufffd" not in t)
        group = classes.setdefault(t, j) if valid else j
        groupsize = len(t)
        shapes.append(
            [
                np.log1p(min(32, groupsize)),
                groupsize <= 2,
                t.isalpha(),
                t.isdigit(),
                word.istitle() or word.isupper(),
                word.islower(),
                s != s.lstrip(),
                word.isascii(),
            ]
        )
        grp.append(group)
        if valid and len(t) >= 3:
            keys.append(
                [
                    starts.setdefault(t[:2], len(starts)),
                    ends.setdefault(t[-2:], len(ends)),
                ]
            )
        else:
            keys.append([-1, -1])
    return (
        np.asarray(grp, np.int32),
        np.asarray(shapes, np.float32),
        np.asarray(keys, np.int32),
    )


def surface_features(dictionary, visible, keep):
    group, shape, keys = dictionary
    pool = visible[keep] if keep.any() else visible
    ref = keys[pool]
    features = [shape, np.isin(group, group[visible])[:, None]]
    for last in [False, True]:
        k = ref[-1:] if last else ref
        for j in (0, 1):
            features.append(((keys[:, j] >= 0) & np.isin(keys[:, j], k[:, j]))[:, None])
    return np.concatenate(features, 1).astype(np.float32)


def standard(x):
    return (x - x.mean(-1, keepdim=True)) / x.std(
        -1, keepdim=True, unbiased=False
    ).clamp_min(1e-6)


def assemble(scores, trace, norms, context):
    # Each layer-band summary, location and context statistic is independent of labels.
    n_current = 24
    current = scores[:n_current]
    earlier = scores[n_current:]
    mid = trace[:n_current, 2]
    spread = mid.max().clamp_min(1)
    bands = (mid * 3 / (spread + 1)).long().clamp(0, 2)
    parts = [current[bands == j].amax(0) for j in range(3)]
    parts.extend([earlier[trace[n_current:, 0] == j].amax(0) for j in [1, 2]])
    parts.extend([scores.amax(0), scores.mean(0), scores.std(0, unbiased=False)])
    parts.extend([n.log().clamp(-10, 10) for n in norms])
    X = torch.cat([torch.stack(parts, 1), context], 1)
    assert X.size(1) == len(COLUMNS) and torch.isfinite(X).all()
    return X


def training_sample(x, labels, mask, seed, n=6144):
    # Stratified hard negatives, plus a random support set. All accepted forms are
    # positive. A prompt contributes the same total mass regardless of target count.
    dev = x.device
    rng = torch.Generator(device=dev).manual_seed(seed)
    legal = torch.ones(len(x), device=dev, dtype=torch.bool)
    legal[mask] = False
    y = torch.zeros(len(x), device=dev)
    for forms in labels.values():
        loc = torch.as_tensor(sorted(set(forms)), device=dev)
        assert legal[loc].all()
        y[loc] += 1 / (len(loc) * len(labels))
    cols = x[:, [5, 10, 14]].clone()
    cols[~legal] = -torch.inf
    priority = torch.rand(len(x), generator=rng, device=dev)
    priority[~legal] = -torch.inf
    priority[cols.topk(700, dim=0).indices.flatten()] += 2
    priority[y > 0] += 5
    ix = priority.topk(n).indices
    assert y[ix].sum().sub(1.0).abs() < 1e-5
    return x[ix].cpu(), y[ix].cpu()


def fit(X, y, p, reg=0.075):
    # Standardization and fitting see the supplied folds only. Fit in a small fixed
    # dimension. No word-specific intercepts, dictionaries of labels or task routing.
    X = X[:, :, :p].contiguous()
    mu = X.mean((0, 1))
    sd = X.std((0, 1), unbiased=False).clamp_min(0.1)
    x = ((X - mu) / sd).clamp(-7, 7)
    w = torch.zeros(p, device=x.device, requires_grad=True)
    opt = torch.optim.LBFGS(
        [w], lr=0.8, max_iter=60, line_search_fn="strong_wolfe", tolerance_change=1e-7
    )

    def closure():
        opt.zero_grad()
        scores = x @ w
        loss = (
            -(y * scores.log_softmax(-1)).sum(-1).mean() + 0.5 * reg * w.square().sum()
        )
        loss.backward()
        return loss

    opt.step(closure)
    assert torch.isfinite(w).all()
    return dict(
        columns=COLUMNS[:p],
        center=mu.tolist(),
        scale=sd.tolist(),
        coefs=w.detach().tolist(),
        penalty=reg,
    )


def predict(x, model):
    vec = lambda key: x.new_tensor(model[key])
    n = len(model["coefs"])
    return ((x[..., :n] - vec("center")) / vec("scale")).clamp(-7, 7) @ vec("coefs")
