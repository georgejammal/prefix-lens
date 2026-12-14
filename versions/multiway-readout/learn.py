"""Fit one-list evidence rankers on the official 80-prompt calibration set."""

import argparse
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/Qwen-multiway-readout"
OLD = ROOT / "outputs/Prompt-selected-Qwen"
sys.path.insert(
    0, str(Path(__file__).resolve().parents[2] / "third_party/jpp_lens/src")
)
from lens_evals.eval_utils import candidate_token_ids

TOKENIZER = AutoTokenizer.from_pretrained(ROOT / "work/q27tok", local_files_only=True)
VISIBLE = {
    r["uid"]: r["text"]
    for rows in json.loads((OLD / "visible-prompts.json").read_text()).values()
    for r in rows
}
# Validation and fitting use the training part only.
FAMILY_ORDER = [
    "real",
    "other_real",
    "k2",
    "cross2",
    "k3",
    "cross3",
    "k4",
    "cross4",
    "k8",
    "cross8",
    "center4",
    "contrast4",
]
GROUPS = {
    "real": ["real"],
    "pair": ["real", "k2"],
    "triple": ["real", "k2", "k3"],
    "quad": ["real", "k2", "k3", "k4"],
    "eight": ["real", "k2", "k3", "k4", "k8"],
    "cross": [
        "real",
        "other_real",
        "k2",
        "cross2",
        "k3",
        "cross3",
        "k4",
        "cross4",
        "k8",
        "cross8",
    ],
    "adjusted": FAMILY_ORDER,
}
DEPTH = {
    "real": 3,
    "pair": 2,
    "triple": 3,
    "quad": 4,
    "eight": 6,
    "cross": 4,
    "adjusted": 4,
}
SEED = 241207
RANK = np.log(65 / np.arange(1, 66)) / np.log(65)
RANK = np.concatenate([[0], RANK]).astype("f")


def alias_lookup():
    path = OUT / "token-groups.npz"
    if not path.exists():
        size = 248320
        ids = np.arange(size)
        forms = TOKENIZER.batch_decode(
            [[int(x)] for x in ids], clean_up_tokenization_spaces=False
        )
        seen = {}
        groups = []
        for i, text in enumerate(forms):
            key = text.strip().lower()
            if not key or "\ufffd" in key:
                key = f"\0{i}"
            groups.append(seen.setdefault(key, len(seen)))
        np.savez_compressed(
            path,
            groups=np.array(groups, np.int32),
            lengths=np.array([min(255, len(x.strip())) for x in forms], np.uint8),
            leading=np.array([x[:1].isspace() for x in forms], np.uint8),
        )
    with np.load(path) as data:
        return {k: data[k] for k in data.files}


def build(uid, lookup):
    with np.load(OUT / "evidence" / f"{uid}.npz") as data:
        assert data["uid"].item() == uid and data["families"].tolist() == FAMILY_ORDER
        ids = data["ids"]
        best = data["best"].T
        votes = data["v10"].T
        support = data["v64"].T
        current = data["real"]
        prev = data["other"]
    idx = np.searchsorted(ids, current)
    assert np.array_equal(ids[idx], current)
    current_strength = np.zeros((len(ids), 63), np.float32)
    current_strength[idx, np.arange(63)[:, None]] = RANK[np.arange(1, 65)]
    previous_strength = np.zeros((len(ids), 24), np.float32)
    ix = np.searchsorted(ids, prev)
    assert np.array_equal(ids[ix], prev)
    for view, row in enumerate(ix):
        layer, lag = divmod(view, 3)
        band = 3 * min(7, layer // 8) + lag
        previous_strength[row, band] = np.maximum(
            previous_strength[row, band], RANK[np.arange(1, 65)]
        )
    group = lookup["groups"][ids]
    text = VISIBLE[uid]

    def constant(x):
        return np.full(len(ids), x, dtype="f")

    base = [
        np.log1p(ids) / 12,
        lookup["lengths"][ids] / 20,
        lookup["leading"][ids],
        constant(np.log1p(len(text)) / 6),
        constant(text.count("\n")),
        constant(sum(ord(c) > 127 for c in text) / max(1, len(text))),
        constant(text.endswith((" ", '"', "“", "«"))),
    ]
    features = [np.column_stack(base).astype("f"), current_strength, previous_strength]
    blocks = {
        "base": list(range(len(base) + 63)),
        "previous": list(range(len(base) + 63, len(base) + 63 + 24)),
    }
    col = len(base) + 63 + 24
    for f, name in enumerate(FAMILY_ORDER):
        count = 63 if name == "real" else 189 if name == "other_real" else 1024
        feats = np.column_stack(
            [
                RANK[best[:, f]],
                np.log1p(votes[:, f]) / np.log1p(count),
                np.log1p(support[:, f]) / np.log1p(count),
            ]
        )
        features.append(feats.astype("f"))
        blocks[name] = list(range(col, col + 3))
        col += 3
    return dict(
        uid=uid,
        ids=ids,
        group=group,
        X=np.ascontiguousarray(np.concatenate(features, axis=1)),
        best=best,
        blocks=blocks,
    )


def columns(record, mode):
    blocks = record["blocks"]
    names = (
        ["base"] + (["previous"] if "other_real" in GROUPS[mode] else []) + GROUPS[mode]
    )
    return [i for name in names for i in blocks[name]]


def gold(rows):
    return {
        r["uid"]: [
            set(v)
            for w in r["intermediates"]
            if (v := candidate_token_ids(TOKENIZER, w))
        ]
        for r in rows
    }


def eligible(record, mode):
    indexes = [record.get("families", FAMILY_ORDER).index(x) for x in GROUPS[mode]]
    return record["best"][:, indexes].min(1) <= 64


def fit(records, refs, truth, mode):
    from sklearn.ensemble import HistGradientBoostingClassifier

    tasks = Counter(r["task"] for r in refs)
    rng = np.random.default_rng(SEED)
    xx = []
    yy = []
    ww = []
    for rec, row in zip(records, refs):
        positive = np.isin(rec["ids"], list(set.union(*truth[row["uid"]])))
        pool = eligible(rec, mode)
        pos = np.flatnonzero(positive & pool)
        if not len(pos):
            continue
        neg = np.flatnonzero(~positive & pool)
        # Hard negatives and random candidates both feature in training.
        indexes = [rec.get("families", FAMILY_ORDER).index(k) for k in GROUPS[mode]]
        difficulty = rec["best"][neg][:, indexes].min(1) + rng.uniform(0, 1, len(neg))
        hard = neg[np.argsort(difficulty)[:160]]
        remaining = np.setdiff1d(neg, hard)
        random = rng.choice(remaining, min(160, len(remaining)), replace=False)
        neg = np.concatenate([hard, random])
        keep = np.concatenate([pos, neg])
        xx.append(rec["X"][keep][:, columns(rec, mode)])
        yy.append(np.r_[np.ones(len(pos)), np.zeros(len(neg))])
        w = np.r_[
            np.full(len(pos), 0.30 / len(pos)), np.full(len(neg), 0.70 / len(neg))
        ]
        ww.append(w / tasks[row["task"]])
    X = np.concatenate(xx)
    y = np.concatenate(yy)
    weights = np.concatenate(ww)
    model = HistGradientBoostingClassifier(
        max_depth=DEPTH[mode],
        max_leaf_nodes=16,
        min_samples_leaf=14,
        max_iter=72,
        learning_rate=0.075,
        l2_regularization=2.0,
        max_bins=48,
        early_stopping=False,
        random_state=SEED,
    )
    model.fit(X, y, sample_weight=weights / weights.mean())
    return model


def ranked(rec, mode, model):
    keep = np.flatnonzero(eligible(rec, mode))
    score = model.decision_function(rec["X"][keep][:, columns(rec, mode)])
    # Tied tree outputs use vote/rank from the same permitted families.
    f = [rec.get("families", FAMILY_ORDER).index(x) for x in GROUPS[mode]]
    tie = RANK[rec["best"][keep][:, f]].mean(1)
    order = keep[np.lexsort((rec["ids"][keep], -tie, -score))]
    raw = rec["ids"][order[:20]].tolist()
    _, first = np.unique(rec["group"][order], return_index=True)
    alias = rec["ids"][order[np.sort(first)[:20]]].tolist()
    assert len(raw) == len(alias) == 20
    return raw, alias


def hits(top, targets, k):
    visible = set(top[:k])
    return np.mean([bool(t & visible) for t in targets])


def train(lookup):
    from sklearn.model_selection import StratifiedKFold

    refs = json.loads((OLD / "reference-labels.json").read_text())["fit"]
    train = [build(r["uid"], lookup) for r in refs]
    truth = gold(refs)
    strat = [r["task"] for r in refs]
    folds = list(
        StratifiedKFold(5, shuffle=True, random_state=SEED).split(train, strat)
    )
    validation = {}
    models = {}
    for mode in GROUPS:
        predicted = {}
        for tr, va in folds:
            model = fit([train[i] for i in tr], [refs[i] for i in tr], truth, mode)
            for i in va:
                predicted[refs[i]["uid"]] = ranked(train[i], mode, model)
        for idx, suffix in enumerate(("raw", "aliases")):
            task_scores = [
                np.mean(
                    [
                        hits(predicted[r["uid"]][idx], truth[r["uid"]], 10)
                        for r in refs
                        if r["task"] == t
                    ]
                )
                for t in sorted(set(strat))
            ]
            validation[mode + "_" + suffix] = float(np.mean(task_scores))
        models[mode] = fit(train, refs, truth, mode)
        print(
            mode,
            [
                (k, round(v, 4))
                for k, v in validation.items()
                if k.startswith(mode + "_")
            ],
            flush=True,
        )
    winner = max(validation, key=validation.get)
    with (OUT / "models.pkl").open("wb") as f:
        pickle.dump(models, f)
    (OUT / "selection.json").write_text(
        json.dumps(
            {"winner": winner, "cv_macro_at10": validation, "seed": SEED}, indent=2
        )
    )
    print("Selected", winner, flush=True)


def predict(lookup):
    with (OUT / "models.pkl").open("rb") as f:
        models = pickle.load(f)
    output = {}
    for uid in sorted(VISIBLE):
        if uid.startswith("fit-"):
            continue
        rec = build(uid, lookup)
        lists = {}
        for mode, model in models.items():
            raw, alias = ranked(rec, mode, model)
            lists[mode + "_raw"] = raw
            lists[mode + "_aliases"] = alias
        output[uid] = lists
    assert len(output) == 389
    path = OUT / "predictions.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(output, separators=(",", ":")))
    tmp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=["prepare", "fit", "predict"])
    step = parser.parse_args().step
    lookup = alias_lookup()
    if step == "fit":
        train(lookup)
    if step == "predict":
        predict(lookup)
