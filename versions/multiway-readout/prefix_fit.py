"""Evaluate the marginal contribution of every prefix position to a single list."""

import argparse
import json
import pickle
import numpy as np
from sklearn.model_selection import StratifiedKFold
from learn import (
    OLD,
    OUT,
    FAMILY_ORDER,
    DEPTH,
    GROUPS,
    SEED,
    RANK,
    VISIBLE,
    alias_lookup,
    build,
    gold,
    fit,
    ranked,
    hits,
)
from augment import Memory, signature, lexical, with_extra

FAR = [
    "prefix_real",
    "prefix_center",
    "prefix_change",
    "far2",
    "far3",
    "far4",
    "far8",
    "far_center4",
]
GROUPS["prefix"] = FAMILY_ORDER + FAR
DEPTH["prefix"] = 4


def expanded(uid, lookup):
    rec = build(uid, lookup)
    with np.load(OUT / "prefix-evidence" / (uid + ".npz")) as z:
        assert (
            z["uid"].item() == uid
            and list(z["families"]) == FAR
            and z["cosine"].item() > 0.95
        )
        extra_ids = z["ids"]
        counts = z["counts"]
        br = z["best"].T
        votes = z["v10"].T
        supp = z["v64"].T
    allids = np.union1d(rec["ids"], extra_ids)
    oldix = np.searchsorted(allids, rec["ids"])
    newix = np.searchsorted(allids, extra_ids)
    dim = rec["X"].shape[1]
    X = np.zeros((len(allids), dim + 3 * len(FAR)), np.float32)
    X[:, 0] = np.log1p(allids) / 12
    X[:, 1] = lookup["lengths"][allids] / 20
    X[:, 2] = lookup["leading"][allids]
    X[:, 3:7] = rec["X"][0, 3:7]
    X[oldix, :dim] = rec["X"]
    best = np.full((len(allids), len(FAMILY_ORDER) + len(FAR)), 65, np.uint8)
    best[oldix, : len(FAMILY_ORDER)] = rec["best"]
    best[newix, len(FAMILY_ORDER) :] = br
    blocks = rec["blocks"].copy()
    for j, name in enumerate(FAR):
        sl = slice(dim + 3 * j, dim + 3 * j + 3)
        X[newix, sl] = np.column_stack(
            [
                RANK[br[:, j]],
                np.log1p(votes[:, j]) / np.log1p(counts[j]),
                np.log1p(supp[:, j]) / np.log1p(counts[j]),
            ]
        )
        blocks[name] = list(range(sl.start, sl.stop))
    return dict(
        uid=uid,
        ids=allids,
        X=X,
        group=lookup["groups"][allids],
        blocks=blocks,
        best=best,
        families=FAMILY_ORDER + FAR,
    )


def run(step):
    lookup = alias_lookup()
    refs = json.loads((OLD / "reference-labels.json").read_text())["fit"]
    truth = gold(refs)
    records = [expanded(r["uid"], lookup) for r in refs]
    if step == "fit":
        validation = {"prefix_hidden": [], "prefix_hybrid": []}
        folds = StratifiedKFold(5, shuffle=True, random_state=SEED).split(
            records, [r["task"] for r in refs]
        )
        lex = [lexical(r) for r in records]
        sig = [signature(r, lookup) for r in records]
        for tr, va in folds:
            mem = Memory([records[i] for i in tr], [refs[i] for i in tr], truth, lookup)
            for mode in validation:
                augmented = (
                    records
                    if mode == "prefix_hidden"
                    else [
                        with_extra(r, np.column_stack([mem.query(r, s), x]))
                        for r, s, x in zip(records, sig, lex)
                    ]
                )
                model = fit(
                    [augmented[i] for i in tr], [refs[i] for i in tr], truth, "prefix"
                )
                for i in va:
                    top = ranked(augmented[i], "prefix", model)[1]
                    validation[mode].append(
                        (refs[i]["task"], float(hits(top, truth[refs[i]["uid"]], 10)))
                    )
        cv = {
            m: float(
                np.mean(
                    [
                        np.mean([v for t, v in rows if t == task])
                        for task in sorted(set(t for t, v in rows))
                    ]
                )
            )
            for m, rows in validation.items()
        }
        mem = Memory(records, refs, truth, lookup)
        models = {}
        for mode in validation:
            augmented = (
                records
                if mode == "prefix_hidden"
                else [
                    with_extra(r, np.column_stack([mem.query(r, s), x]))
                    for r, s, x in zip(records, sig, lex)
                ]
            )
            models[mode] = fit(augmented, refs, truth, "prefix")
        with (OUT / "prefix-models.pkl").open("wb") as f:
            pickle.dump(models, f)
        (OUT / "prefix-selection.json").write_text(
            json.dumps({"winner": max(cv, key=cv.get), "cv_macro_at10": cv}, indent=2)
        )
        print(cv, flush=True)
        return
    with (OUT / "prefix-models.pkl").open("rb") as f:
        models = pickle.load(f)
    mem = Memory(records, refs, truth, lookup)
    result = {}
    for uid in sorted(VISIBLE):
        if uid.startswith("fit-"):
            continue
        rec = expanded(uid, lookup)
        aug = with_extra(
            rec, np.column_stack([mem.query(rec, signature(rec, lookup)), lexical(rec)])
        )
        result[uid] = {
            "prefix_hidden": ranked(rec, "prefix", models["prefix_hidden"])[1],
            "prefix_hybrid": ranked(aug, "prefix", models["prefix_hybrid"])[1],
        }
    path = OUT / "prefix-predictions.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, separators=(",", ":")))
    tmp.replace(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=("fit", "predict"))
    run(p.parse_args().step)
