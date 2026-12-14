"""Sensitivity to calibration-target reuse and changing model cohorts."""

import numpy as np
from audit import load, BENCH, OUT
from metrics import write


def report(m):
    fit = load(OUT.parent / "staged-attention-v1/previous" / f"{m}-fit.json")
    held = load(BENCH / (m + ".json"))
    train = {(task, item) for task, item, y in fit}
    assert len(train) == len(fit) == dict(olmo=54, qwen=80)[m]
    assert train.isdisjoint((c["task"], c["item"]) for c in held)
    seen = set().union(*(set(v) for task, item, y in fit for v in y.values()))
    with np.load(OUT / m / "centroid/groups.npz") as a:
        groups = a["groups"]
    words = set(groups[list(seen)])
    saved = np.load(OUT / m / "metrics.npz")
    y = saved["first"][:, :, 2] > 0
    names = saved["names"].tolist()
    g = saved["groups"]
    tasks = saved["tasks"]
    observed = []
    typed = []
    visible = []
    for row in held:
        for target, forms in row["labels"].items():
            observed.append(not seen.isdisjoint(forms))
            typed.append(not words.isdisjoint(groups[forms]))
            visible.append(not set(groups[row["ids"]]).isdisjoint(groups[forms]))
    unseen = ~np.asarray(typed)
    assert len(y) == len(unseen)
    summary = []
    stats = []
    for t in sorted(set(tasks)):
        sub = tasks[g] == t
        summary.append(
            dict(
                model=m,
                task=t,
                calibration=sum(tag == t for tag, _, _ in fit),
                held=int((tasks == t).sum()),
                targets=int(sub.sum()),
                overlap_id=int(np.sum(sub & observed)),
                overlap_word=int(np.sum(sub & typed)),
                visible_word=int(np.sum(sub & visible)),
                neither=int(np.sum(sub & unseen & ~np.asarray(visible))),
            )
        )
    for subset, take in [
        ("no_fit_form", unseen),
        ("no_fit_or_visible_form", unseen & ~np.asarray(visible)),
    ]:
        denominators = np.bincount(g[take], minlength=len(tasks))
        per = np.zeros((len(tasks), len(names)))
        np.add.at(per, g[take], y[take])
        per /= np.maximum(1, denominators)[:, None]
        means = []
        for t in sorted(set(tasks)):
            valid = (tasks == t) & (denominators > 0)
            if valid.any():
                means.append(per[valid].mean(0))
        score = np.mean(means, axis=0)
        for j, k in enumerate(names):
            stats.append(
                dict(
                    model=m,
                    subset=subset,
                    method=k,
                    tasks=len(means),
                    targets=int(take.sum()),
                    prompts=int((denominators > 0).sum()),
                    hits=int(y[take, j].sum()),
                    macro=round(float(100 * score[j]), 5),
                )
            )
    write(OUT / m / "unseen-targets.csv", stats)
    write(OUT / m / "disjointness.csv", summary)
    print(
        m,
        len(train),
        "fit",
        len(held),
        "test",
        len(y),
        "targets",
        unseen.sum(),
        "unseen",
        sum(visible),
        "echoes",
    )


if __name__ == "__main__":
    for m in ["olmo", "qwen"]:
        report(m)
