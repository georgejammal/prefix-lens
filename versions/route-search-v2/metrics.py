"""Offline evaluation. All input files contain locked predictions. No method selection here."""

from audit import OUT, BENCH, PHASES, load
import csv, sys, json
import numpy as np

CUTS = [7, 20, 50, 100]
TOP = [1, 5, 10]


def write(p, rows):
    with open(p, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=rows[0].keys())
        wr.writeheader()
        wr.writerows(rows)


def values(a):
    return [round(float(v), 5) for v in a]


def evaluate(m, phases):
    cases = load(BENCH / (m + ".json"))
    tasks = np.array([r["task"] for r in cases])
    gold = [
        (i, t, v, bool(set(v) & set(c["ids"])))
        for i, c in enumerate(cases)
        for t, v in c["labels"].items()
    ]
    n = len(cases)
    assert (n, len(gold)) == ({"qwen": (329, 526), "olmo": (227, 286)})[m]
    groups = np.array([r[0] for r in gold])
    literal = np.array([r[3] for r in gold])
    names = []
    length = []
    cost = []
    combined = []
    diversity = []
    for phase in phases:
        with np.load(OUT / m / (phase + "-predictions.npz")) as f:
            keys = f["names"].tolist()
            pred = f["pred"]
            names += keys
            length.append(f["length"])
            cost.append(f["costs"])
            t = np.zeros((len(gold), len(keys), len(TOP)), np.int16)
            for k, (i, target, forms, visible) in enumerate(gold):
                matches = np.isin(pred[i], forms)
                for a, cut in enumerate(TOP):
                    hit = matches[:, :, :cut].any(2)
                    t[k, :, a] = np.where(hit.any(1), 1 + np.argmax(hit, axis=1), 0)
            combined.append(t)
            unique = np.zeros((n, len(keys), len(CUTS)), np.int16)
            for i in range(n):
                for j, c in enumerate(CUTS):
                    sorted_ids = np.sort(
                        pred[i, :, :c, :].reshape(len(keys), -1), axis=1
                    )
                    unique[i, :, j] = (np.diff(sorted_ids, axis=1) != 0).sum(1) + (
                        sorted_ids[:, 0] >= 0
                    )
            diversity.append(unique)
            print("graded", m, phase, len(keys), flush=True)
    assert len(set(names)) == len(names)
    first = np.concatenate(combined, axis=1)
    sizes = np.concatenate(length, axis=1)
    costs = np.concatenate(cost, axis=1)
    unique = np.concatenate(diversity, axis=1)
    assert np.all((costs > 0) & (costs <= 200)) and np.all(sizes <= 100)
    start = np.isin(first[:, :, 2], np.arange(1, 8))
    base_changes = {}
    for j, k in enumerate(names):
        lens = "jpp" if k.startswith("jpp.") else "logit"
        diff = np.flatnonzero(
            start[:, j] != start[:, names.index(lens + ".seven.plain")]
        ).tolist()
        if diff:
            base_changes[k] = diff
    (OUT / m / "first-seven-hit-audit.json").write_text(
        json.dumps(base_changes, indent=2)
    )
    # First successful list for every target is sufficient to reproduce the complete curves.
    rows = []
    for j, (i, t, forms, flag) in enumerate(gold):
        r = cases[i]
        rows.append(
            dict(
                model=m,
                index=i,
                task=r["task"],
                item=r["item"],
                target=t,
                literal=int(flag),
                **dict(zip(names, first[j, :, 2].tolist(), strict=True)),
            )
        )
    write(OUT / m / "first-hit.csv", rows)
    results = []
    all_tasks = sorted(set(tasks))
    for tag, accept in [("all", np.ones(len(gold), bool)), ("no_literal", ~literal)]:
        count = np.bincount(groups[accept], minlength=n)
        for ci, cut in enumerate(CUTS):
            valid = (first > 0) & (first <= cut)
            by_case = np.zeros((n, len(names), len(TOP)))
            np.add.at(by_case, groups[accept], valid[accept])
            by_case /= np.maximum(1, count)[:, None, None]
            macro = np.mean(
                [by_case[(tasks == task) & (count > 0)].mean(0) for task in all_tasks],
                0,
            )
            for task in [*all_tasks, "macro"]:
                keep = (
                    (count > 0) if task == "macro" else ((tasks == task) & (count > 0))
                )
                target_mask = accept & keep[groups]
                means = macro if task == "macro" else by_case[keep].mean(0)
                hits = valid[target_mask].sum(0)
                row_cost = costs[keep]
                row_n = np.minimum(cut, sizes[keep])
                distinct = unique[keep, :, ci].mean(0)
                for j, k in enumerate(names):
                    r = means[j] * 100
                    results.append(
                        dict(
                            model=m,
                            method=k,
                            subset=tag,
                            task=task,
                            list_cap=cut,
                            prompts=int(keep.sum()),
                            targets=int(target_mask.sum()),
                            hits10=int(hits[j, 2]),
                            recall1=round(r[0], 5),
                            recall5=round(r[1], 5),
                            recall10=round(r[2], 5),
                            mean_lists=round(float(row_n[:, j].mean()), 3),
                            max_lists=int(row_n[:, j].max()),
                            mean_distinct=round(float(distinct[j]), 3),
                            mean_policy_readouts=round(float(row_cost[:, j].mean()), 3),
                            max_policy_readouts=int(row_cost[:, j].max()),
                        )
                    )
    write(OUT / m / "scores.csv", results)
    np.savez_compressed(
        OUT / m / "metrics.npz",
        names=names,
        first=first,
        groups=groups,
        literal=literal,
        tasks=tasks,
        unique=unique,
        sizes=sizes,
        costs=costs,
    )
    print(
        m,
        "first-seven hit changes",
        len(base_changes),
        "max reads",
        costs.max(),
        "max returns",
        sizes.max(),
        flush=True,
    )


def pairs(m):
    with np.load(OUT / m / "metrics.npz") as a:
        first = a["first"][:, :, 2]
        groups = a["groups"]
        tasks = a["tasks"]
        names = a["names"].tolist()
    hits = first > 0
    obs = np.zeros((len(tasks), len(names)))
    np.add.at(obs, groups, hits)
    obs /= np.bincount(groups)[:, None]
    rng = np.random.default_rng(62021)
    # The identical, stratified resamples are reused for every method and its control.
    weights = np.zeros((10000, len(tasks)), dtype=np.float64)
    for task in sorted(set(tasks)):
        ids = np.flatnonzero(tasks == task)
        n = len(ids)
        weights[:, ids] = rng.multinomial(n, np.full(n, 1.0 / n), size=len(weights)) / (
            5 * n
        )
    boot = weights @ obs * 100
    macro = np.mean([obs[tasks == t].mean(0) for t in sorted(set(tasks))], 0) * 100
    rows = []
    uncertainty = []
    for j, k in enumerate(names):
        l = "jpp" if k.startswith("jpp.") else "logit"
        cil, cih = np.percentile(boot[:, j], [2.5, 97.5])
        uncertainty.append(
            dict(
                model=m,
                method=k,
                recall10=round(macro[j], 4),
                lo=round(cil, 4),
                hi=round(cih, 4),
            )
        )
        refs = [
            "jpp.seven.plain",
            "jpp.current.plain",
            "jpp.seven.unique",
            "jpp.current.unique",
            l + ".seven.plain",
            l + ".current.plain",
            l + ".seven.unique",
            l + ".current.unique",
            l + ".single.plain",
            l + ".single.coverage_unique",
            l + ".recent.plain",
            l + ".recent.coverage_unique",
            l + ".uniform.plain",
            l + ".route_uniform.plain",
            "learned.init.plain",
            l + ".tree.control_unique",
            l + ".final.strict",
        ]
        if ".surface." in k or ".centroid." in k:
            parts = k.split(".")
            for schedule in ["seven", "current", "single", "prefix", "cue_only"]:
                refs.append(".".join(parts[:2] + [schedule] + parts[3:]))
        if ".adaptive." in k:
            refs.extend(
                [
                    b
                    for b in names
                    if b.startswith(l + ".adaptive.control")
                    and b.endswith(k.split(".")[-1])
                ]
            )
        if ".learnedcue." in k:
            refs.extend(
                [
                    "learned.learnedcue.init." + k.split(".")[-1],
                    "logit.centroid.prefix",
                    "logit.centroid.seven",
                ]
            )
        if ".tangent." in k:
            refs.extend([l + ".tangent.first"])
        if ".ranker." in k:
            refs.extend(
                [
                    l + ".centroid.native",
                    l + ".ranker.state_" + k.split("_")[-1],
                    l + ".ranker.semantic_" + k.split("_")[-1],
                    l + ".centroid.seven",
                ]
            )
        if ".pursuit." in k:
            refs.extend(
                [
                    l + ".pursuit.seven",
                    l + ".pursuit.chosen",
                    k + "_seed",
                    l + ".tangent.residual",
                    l + ".centroid.native",
                ]
            )
        if ".simple." in k:
            refs.extend(
                [
                    l + ".simple." + v + "." + k.split(".")[-1]
                    for v in ["current", "single", "layer", "time", "joint"]
                ]
            )
            refs.extend([l + ".centroid.seven", l + ".centroid.native"])
        if ".blend." in k:
            refs.extend(
                [
                    l + ".blend." + v + "." + k.split(".")[-1]
                    for v in ["seven", "single", "time", "joint", "cue"]
                ]
            )
            refs.extend(
                [
                    l + ".centroid.seven",
                    l + ".centroid.native",
                    l + ".simple.joint.context",
                    l + ".blend.joint.without_affix",
                    l + ".blend.joint.without_type",
                ]
            )
        if ".fusion." in k:
            refs.extend(
                [
                    l + ".fusion." + v + "." + k.split(".")[-1]
                    for v in ["seven", "current", "single", "time", "joint"]
                ]
            )
            refs.extend(
                [
                    l + ".centroid.seven",
                    l + ".centroid.native",
                    l + ".ranker.form_word",
                    l + ".fusion.joint.lexical",
                    l + ".fusion.joint.chosen",
                ]
            )
        if ".mass." in k:
            suffix = ".".join(k.split(".")[-2:])
            refs.extend(
                [
                    l + ".mass." + v + "." + suffix
                    for v in ["seven", "single", "time", "joint"]
                ]
            )
            refs.extend(
                [
                    l + ".centroid.seven",
                    l + ".simple.time.context",
                    l + ".ranker.form_word",
                    l + ".blend.time.full",
                ]
            )
        for ref in dict.fromkeys(refs):
            if ref not in names or k == ref:
                continue
            b = names.index(ref)
            ci = np.percentile(boot[:, j] - boot[:, b], [2.5, 97.5])
            rows.append(
                dict(
                    model=m,
                    method=k,
                    reference=ref,
                    delta_pp=round(macro[j] - macro[b], 4),
                    lo=round(ci[0], 4),
                    hi=round(ci[1], 4),
                    gained=int(np.sum(hits[:, j] & ~hits[:, b])),
                    lost=int(np.sum(~hits[:, j] & hits[:, b])),
                )
            )
    write(OUT / m / "paired.csv", rows)
    write(OUT / m / "uncertainty.csv", uncertainty)


def main(model):
    phases = [p for p in PHASES if (OUT / model / (p + "-predictions.npz")).is_file()]
    assert "core" in phases
    evaluate(model, phases)
    pairs(model)


if __name__ == "__main__":
    for model in sys.argv[1:] or ["olmo", "qwen"]:
        main(model)
