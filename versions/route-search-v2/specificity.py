"""Strict exposure controls and same-task distractors, evaluated only after prediction.
Each held-out target is paired with every prompt in its task that does not share
any of that target's accepted IDs. These estimates intentionally use no task at inference.
"""

import sys
import numpy as np
from audit import load, OUT, BENCH, PHASES
from controls import ordered
from metrics import write

INF = 1001


def metadata(cases, other, words):
    common = {(r["task"], r["item"]): r for r in other}
    aligned = []
    original = []
    labelsets = []
    group = []
    seen = []
    ids = []
    t = []
    for i, c in enumerate(cases):
        o = common.get((c["task"], c["item"]))
        aligned.append(o is not None and set(o["labels"]) == set(c["labels"]))
        labelsets.append(set().union(*map(set, c["labels"].values())))
        for f in c["labels"].values():
            original.append(not set(f).isdisjoint(c["ids"]))
            seen.append(not set(words[f]).isdisjoint(words[c["ids"]]))
            ids.append(f)
            group.append(i)
            t.append(c["task"])
    group = np.array(group)
    values = np.unique(np.concatenate(ids))
    lookup = np.full(len(words) + 1, len(values), np.int32)
    lookup[values] = np.arange(len(values))
    flat = lookup[np.concatenate(ids)]
    start = np.cumsum([0] + list(map(len, ids)))[:-1]
    n = len(group)
    tags = np.array(t)
    tasks = np.array([c["task"] for c in cases])
    off = (tasks[:, None] == tags) & np.asarray(
        [[s.isdisjoint(f) for f in ids] for s in labelsets]
    )
    assert off.sum(0).min() > 0 and not off[group, np.arange(n)].any()

    def weight(eligible):
        w = eligible / np.maximum(np.bincount(group, weights=eligible)[group], 1)
        for task in sorted(set(tags)):
            m = tags == task
            w[m] /= max(w[m].sum(), 1)
        return w / w.sum()

    return dict(
        group=group,
        lookup=lookup,
        flat=flat,
        start=start,
        off=off,
        size=len(values) + 1,
        tasks=tasks,
        tags=tags,
        aligned=np.asarray(aligned),
        raw=np.array(original),
        seen=np.array(seen),
        w=weight(np.ones(n, bool)),
        common=weight(np.asarray(aligned)[group]),
        noecho=weight(~np.array(seen)),
    )


def measure(pred, meta):
    n = len(pred)
    ords = np.full((n, meta["size"]), INF, np.int16)
    lists = np.full_like(ords, INF)
    lengths = []
    for i, panels in enumerate(pred):
        ids = ordered(panels)
        lengths.append(len(ids))
        loc = meta["lookup"][ids]
        # Each target vocabulary ID occurs at most once in the ordered union.
        ords[i, loc] = np.arange(1, len(ids) + 1)
        by_panel = panels.ravel()
        np.minimum.at(
            lists[i], meta["lookup"][by_panel], np.arange(len(by_panel)) // 10 + 1
        )

    def collapse(A):
        return np.minimum.reduceat(A[:, meta["flat"]], meta["start"], axis=1)

    unique = collapse(ords)
    panel = collapse(lists)
    own = unique[meta["group"], np.arange(unique.shape[1])]
    self_panel = panel[meta["group"], np.arange(panel.shape[1])]
    assert np.array_equal(own < INF, self_panel < INF)
    return own, self_panel, unique, panel, np.asarray(lengths)


def report(model):
    cases = load(BENCH / (model + ".json"))
    other = load(BENCH / ("olmo.json" if model == "qwen" else "qwen.json"))
    with np.load(OUT / model / "centroid/groups.npz") as a:
        words = a["groups"]
    m = metadata(cases, other, words)
    with np.load(OUT / model / "metrics.npz") as a:
        truth = dict(zip(a["names"].tolist(), a["first"][:, :, 2].T, strict=True))
    # The same stratified prompt draws are paired within each comparison.
    rng = np.random.default_rng(62021)
    boot = np.zeros((10000, len(cases)))
    for t in sorted(set(m["tasks"])):
        loc = np.flatnonzero(m["tasks"] == t)
        ncat = len(loc)
        boot[:, loc] = rng.multinomial(
            ncat, np.full(ncat, 1 / ncat), size=len(boot)
        ) / (5 * ncat)
    effects = []
    table = []
    counts = []
    comparisons = []
    prior = {}
    w = m["w"]
    neg = m["off"]
    g = m["group"]
    n = neg.sum(0)
    for task in sorted(set(m["tasks"])):
        rows = m["tasks"] == task
        targets = m["tags"] == task
        counts.append(
            dict(
                model=model,
                task=task,
                prompts=int(rows.sum()),
                targets=int(targets.sum()),
                common_prompts=int((m["aligned"] & rows).sum()),
                common_targets=int(m["aligned"][g[targets]].sum()),
                echo_id=int(m["raw"][targets].sum()),
                echo_word=int(m["seen"][targets].sum()),
                other_pairs=int(n[targets].sum()),
            )
        )
    for phase in PHASES:
        path = OUT / model / (phase + "-predictions.npz")
        if not path.is_file():
            continue
        with np.load(path) as a:
            names = a["names"].tolist()
            pred = a["pred"]
        for j, k in enumerate(names):
            own, self_panel, allpos, allpanels, lengths = measure(pred[:, j], m)
            assert np.array_equal(np.where(self_panel < INF, self_panel, 0), truth[k])
            prior[k] = (own, lengths)

            def macro(x, w=w):
                return round(float(100 * (x @ w)), 5)

            # Unit of analysis is a target, reweighted hierarchically as in the main metric.
            def otheravg(x):
                return (x * neg).sum(0) / n

            same = own < INF
            off = otheravg(allpos < INF)
            auc = otheravg(
                (allpanels > self_panel).astype(float) + 0.5 * (allpanels == self_panel)
            )
            adjusted = otheravg((allpos > own).astype(float) + 0.5 * (allpos == own))
            table.append(
                dict(
                    model=model,
                    method=k,
                    macro=macro(same),
                    same_task_nonmatching=macro(off),
                    gap_pp=macro(same - off),
                    list_preference=macro(auc),
                    unique_preference=macro(adjusted),
                    common_prompts=macro(same, m["common"]),
                    no_visible_word=macro(same, m["noecho"]),
                    distinct=round(float(lengths.mean()), 2),
                )
            )
        print(model, phase, len(table), flush=True)
    for k, (a, length) in prior.items():
        l = "jpp" if k.startswith("jpp.") else "logit"
        refs = [
            l + ".seven.unique",
            l + ".current.unique",
            l + ".centroid.seven",
            l + ".centroid.current",
            l + ".centroid.native",
            l + ".final.strict",
        ]
        if ".pursuit." in k:
            refs += [l + ".pursuit.seven"]
        for ref in refs:
            if ref == k or ref not in prior:
                continue
            b, base = prior[ref]
            cap = np.minimum(length, base)
            ma = a <= cap[g]
            mb = b <= cap[g]
            per_prompt = np.bincount(g, weights=ma.astype(float) - mb) / np.bincount(g)
            effects.append(per_prompt)
            comparisons.append(
                dict(
                    model=model,
                    method=k,
                    control=ref,
                    mean_n=round(float(cap.mean()), 3),
                    method_recall=macro(ma),
                    control_recall=macro(mb),
                    delta_pp=macro(ma.astype(float) - mb),
                    won=int((ma & ~mb).sum()),
                    lost=int((mb & ~ma).sum()),
                )
            )
    for offset in range(0, len(effects), 64):
        values = boot @ np.stack(effects[offset : offset + 64], axis=1)
        intervals = np.percentile(values * 100, [2.5, 97.5], axis=0)
        for j, (a, b) in enumerate(intervals.T):
            comparisons[offset + j].update(lo=round(float(a), 4), hi=round(float(b), 4))
    write(OUT / model / "task-cohorts.csv", counts)
    write(OUT / model / "specificity.csv", table)
    write(OUT / model / "equal-opportunity.csv", comparisons)


if __name__ == "__main__":
    for model in sys.argv[1:] or ["olmo", "qwen"]:
        report(model)
