"""Cross-fit feature trees with prompt folds on calibration data, then freeze before test."""

import sys, json, time
from collections import defaultdict
import numpy as np
from source_data import SAVE, OUT, FIT, COUNT, raw, freeze, commit
from tree_rank import prepare, fit_tree, apply_tree, evidence, ranked

LENSES = ("jpp", "logit")
BUDGETS = (7, 20, 50, 100)


def options():
    return {
        kind + str(a) + ("_unique" if u else "_plain"): dict(
            kind=kind, amount=a, unique=u
        )
        for u in (False, True)
        for kind, alpha in [
            ("tree", (0.0, 0.3, 0.8, 1.6)),
            ("count", (0.25, -0.25)),
            ("peak", (0.40,)),
        ]
        for a in alpha
    }


def extract(f, lens, norms):
    ids = f[lens + "_ids"]
    features, words, group = evidence(
        ids, f[lens + "_val"], f[lens + "_trace"], f["tokens"], norms
    )
    return ids, features, words, group, f[lens + "_select"]


def predict(data, model, specs):
    ids, features, words, group, order = data
    signals = dict(
        tree=apply_tree(model, features), count=features[:, 2], peak=features[:, 0]
    )
    return {
        name: ranked(ids, group, order, signals[c["kind"]], c["amount"], c["unique"])
        for name, c in specs.items()
    }


def fit(m, folder, src, norms):
    optionset = options()
    folds = json.loads((OUT / m / "training/feedback.json").read_text())["folds"]
    assert len(folds) == FIT[m]
    samples = {l: [] for l in LENSES}
    prompts = []
    data = {l: [] for l in LENSES}
    for i in range(FIT[m]):
        _, r = raw(m, True, i)
        prompts.append((r["task"], r["labels"]))
        with np.load(src / "fit" / f"{i:03d}.npz") as f:
            assert f["tokens"].tolist() == r["ids"] and str(f["item"]) == r["item"]
            for l in LENSES:
                values = extract(f, l, norms)
                ids, features, words, _, _ = values
                samples[l].append(
                    prepare(features, words, r["labels"], ids[:7, :10], 1071 + i)
                )
                data[l].append(values)
    solution = {}
    feedback = {}
    for l in LENSES:
        scores = {k: defaultdict(list) for k in optionset}
        for fold in range(4):
            tree = fit_tree([s for i, s in enumerate(samples[l]) if folds[i] != fold])
            for i, f in enumerate(folds):
                if f != fold:
                    continue
                task, labels = prompts[i]
                outputs = predict(data[l][i], tree, optionset)
                for k, ids in outputs.items():
                    hits = [
                        [np.isin(ids[:b], v).any() for b in BUDGETS]
                        for v in labels.values()
                    ]
                    scores[k][task].append(np.mean(hits, axis=0))
        result = {
            k: (
                100 * np.mean([np.mean(v, axis=0) for v in d.values()], axis=0)
            ).tolist()
            for k, d in scores.items()
        }
        feedback[l] = result
        keep = {}
        for u in (False, True):
            names = [k for k, v in optionset.items() if v["unique"] == u]
            for family in ("tree", "heuristic", "control"):
                choices = [
                    k
                    for k in names
                    if (family == "control" and optionset[k]["amount"] == 0)
                    or (
                        family == "tree"
                        and optionset[k]["kind"] == "tree"
                        and optionset[k]["amount"] > 0
                    )
                    or (family == "heuristic" and optionset[k]["kind"] != "tree")
                ]
                best = max(choices, key=lambda k: (result[k][-1], result[k][-2]))
                keep[family + ("_unique" if u else "_plain")] = optionset[best]
        solution[l] = dict(model=fit_tree(samples[l]), settings=keep)
    commit(folder / "feedback.json", feedback)
    return solution


def main(m, stage):
    folder = OUT / m / stage
    src = SAVE / "wide" / m
    with np.load(src / "norms.npz") as f:
        norms = f["norms"]
    start = time.time()
    path = folder / "frozen.json"
    solution = (
        json.loads(path.read_text()) if path.exists() else fit(m, folder, src, norms)
    )
    sig = freeze(path, solution)
    print(
        "LOCKED decision trees",
        sig,
        "seconds",
        round(time.time() - start, 2),
        flush=True,
    )
    for i in range(COUNT[m]):
        dest = folder / "test" / f"{i:03d}.npz"
        if dest.is_file():
            with np.load(dest) as f:
                assert str(f["signature"]) == sig
            continue
        archive = {"signature": sig}
        with np.load(src / "test" / dest.name) as f:
            for k in ("index", "task", "item", "tokens"):
                archive[k] = f[k]
            for l, c in solution.items():
                values = extract(f, l, norms)
                lists = predict(values, c["model"], c["settings"])
                archive[l + "__selection"] = values[-1]
                archive[l + "__raw"] = values[0][:, :10]
                for name, ids in lists.items():
                    archive[l + "__" + name] = ids
        commit(dest, archive)
        if i % 50 == 0:
            print(i, round(time.time() - start, 1), flush=True)
    commit(folder / "complete.json", dict(signature=sig, count=COUNT[m]))
    print("DONE", m, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
