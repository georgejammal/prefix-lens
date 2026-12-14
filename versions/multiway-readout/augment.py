"""Test fit-only concept retrieval and visible-word compatibility as a separate hybrid reader."""

import argparse
import json
import pickle
import re
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path

import numpy as np
from rapidfuzz.distance import DamerauLevenshtein
from scipy.sparse import csr_matrix, vstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold

from learn import (
    OLD,
    OUT,
    TOKENIZER,
    VISIBLE,
    SEED,
    alias_lookup,
    build,
    fit,
    gold,
    hits,
    ranked,
)

MODES = ("retrieved", "lexical", "both")


@lru_cache(None)
def dictionary():
    path = Path(find_spec("cmudict").origin).parent / "data/cmudict.dict"
    result = {}
    for line in path.read_text().splitlines():
        parts = line.split()
        if not parts or parts[0].startswith(";;;"):
            continue
        key = re.sub(r"\(\d+\)$", "", parts[0]).lower()
        phones = parts[1:]
        stressed = [i for i, p in enumerate(phones) if re.search("[12]$", p)]
        if stressed:
            result.setdefault(key, set()).add(tuple(phones[stressed[-1] :]))
    return result


@lru_cache(None)
def words():
    return [
        x.strip().lower()
        for x in TOKENIZER.batch_decode(
            [[n] for n in range(248320)], clean_up_tokenization_spaces=False
        )
    ]


def lexical(rec):
    text = VISIBLE[rec["uid"]].lower()
    tokens = re.findall(r"[^\W\d_]+", text)
    end = tokens[-1] if tokens else ""
    token_set = set(tokens)
    rhymes = dictionary()
    forms = words()
    features = []
    for index in rec["ids"]:
        w = forms[index]
        common = 0
        for a, b in zip(reversed(w), reversed(end)):
            if a != b:
                break
            common += 1
        features.append(
            [
                w in token_set,
                w == end,
                DamerauLevenshtein.normalized_similarity(end, w),
                min(common, 6) / 6,
                bool(rhymes.get(w, set()) & rhymes.get(end, set())) and w != end,
            ]
        )
    return np.asarray(features, dtype=np.float32)


def signature(rec, lookup):
    with np.load(OUT / "evidence" / (rec["uid"] + ".npz")) as data:
        endpoint = data["real"][:, :20]
    # Sparse bag of concept IDs, retaining the depth band for each occurrence.
    groups = lookup["groups"][endpoint]
    ids = (groups + (np.arange(63) // 8)[:, None] * 248320).ravel()
    values = np.broadcast_to(1 / np.sqrt(np.arange(1, 21)), endpoint.shape).ravel()
    mat = csr_matrix(
        (values, (np.zeros(len(ids), int), ids)),
        shape=(1, 8 * 248320),
        dtype=np.float32,
    )
    return mat / max(float(np.sqrt(mat.multiply(mat).sum())), 1e-9)


class Memory:
    def __init__(self, records, refs, truth, lookup):
        self.uids = [r["uid"] for r in refs]
        self.vectorizer = TfidfVectorizer(
            analyzer="char", ngram_range=(3, 5), sublinear_tf=True, dtype=np.float32
        )
        self.text = self.vectorizer.fit_transform([VISIBLE[u] for u in self.uids])
        self.hidden = vstack([signature(r, lookup) for r in records], format="csr")
        self.aliases = np.unique(
            [
                lookup["groups"][word]
                for u in self.uids
                for target in truth[u]
                for word in target
            ]
        )
        self.positives = np.zeros((len(self.uids), len(self.aliases)), dtype=np.float32)
        for i, u in enumerate(self.uids):
            for target in truth[u]:
                g = lookup["groups"][list(target)]
                self.positives[i, np.searchsorted(self.aliases, g)] = 1

    def query(self, rec, sig):
        uid = rec["uid"]
        text = (
            (self.vectorizer.transform([VISIBLE[uid]]) @ self.text.T).toarray().ravel()
        )
        hidden = (sig @ self.hidden.T).toarray().ravel()
        included = np.ones(len(text), bool)
        if uid in self.uids:
            included[self.uids.index(uid)] = False
        weights = np.stack(
            [np.ones_like(text), text**4, hidden**6, (text * hidden) ** 3]
        )
        weights[:, ~included] = 0
        weights /= np.maximum(weights.sum(1, keepdims=True), 1e-12)
        scores = (weights @ self.positives).T
        output = np.zeros((len(rec["ids"]), scores.shape[1]), np.float32)
        ids = rec["group"]
        valid = np.isin(ids, self.aliases)
        output[valid] = scores[np.searchsorted(self.aliases, ids[valid])]
        return output


def with_extra(rec, addition):
    out = dict(rec)
    cols = list(range(rec["X"].shape[1], rec["X"].shape[1] + addition.shape[1]))
    out["X"] = np.column_stack([rec["X"], addition])
    out["blocks"] = dict(rec["blocks"])
    out["blocks"]["base"] = rec["blocks"]["base"] + cols
    return out


def extra(mode, mem, lex):
    if mode == "both":
        return np.column_stack([mem, lex])
    return mem if mode == "retrieved" else lex


def run(step):
    lookup = alias_lookup()
    refs = json.loads((OLD / "reference-labels.json").read_text())["fit"]
    truth = gold(refs)
    records = [build(r["uid"], lookup) for r in refs]
    lex = [lexical(r) for r in records]
    sig = [signature(r, lookup) for r in records]
    if step == "fit":
        folds = list(
            StratifiedKFold(5, shuffle=True, random_state=SEED).split(
                records, [r["task"] for r in refs]
            )
        )
        validation = {mode: [] for mode in MODES}
        for tr, va in folds:
            mem = Memory([records[i] for i in tr], [refs[i] for i in tr], truth, lookup)
            retrieved = [mem.query(r, s) for r, s in zip(records, sig)]
            for mode in MODES:
                augmented = [
                    with_extra(r, extra(mode, rt, lx))
                    for r, rt, lx in zip(records, retrieved, lex)
                ]
                model = fit(
                    [augmented[i] for i in tr], [refs[i] for i in tr], truth, "adjusted"
                )
                for i in va:
                    top = ranked(augmented[i], "adjusted", model)[1]
                    validation[mode].append(
                        (refs[i]["task"], float(hits(top, truth[refs[i]["uid"]], 10)))
                    )
        cv = {
            m: float(
                np.mean(
                    [
                        np.mean([v for t, v in pairs if t == task])
                        for task in sorted(set(t for t, v in pairs))
                    ]
                )
            )
            for m, pairs in validation.items()
        }
        mem = Memory(records, refs, truth, lookup)
        retrieved = [mem.query(r, s) for r, s in zip(records, sig)]
        models = {}
        for mode in MODES:
            augmented = [
                with_extra(r, extra(mode, rt, lx))
                for r, rt, lx in zip(records, retrieved, lex)
            ]
            models[mode] = fit(augmented, refs, truth, "adjusted")
        with (OUT / "hybrid-models.pkl").open("wb") as f:
            pickle.dump(models, f)
        (OUT / "hybrid-selection.json").write_text(
            json.dumps({"winner": max(cv, key=cv.get), "cv_macro_at10": cv}, indent=2)
        )
        print("Training CV", cv, flush=True)
        return
    mem = Memory(records, refs, truth, lookup)
    with (OUT / "hybrid-models.pkl").open("rb") as f:
        models = pickle.load(f)
    banned = set(json.loads((OUT / "excluded-ids.json").read_text()))
    representatives = {}
    for row in refs:
        for surfaces in truth[row["uid"]]:
            for token in sorted(surfaces - banned):
                group = lookup["groups"][token]
                representatives[group] = min(token, representatives.get(group, token))
    preds = {}
    for uid in sorted(VISIBLE):
        if uid.startswith("fit-"):
            continue
        rec = build(uid, lookup)
        lx = lexical(rec)
        rt = mem.query(rec, signature(rec, lookup))
        preds[uid] = {
            mode: ranked(with_extra(rec, extra(mode, rt, lx)), "adjusted", model)[1]
            for mode, model in models.items()
        }
        text_sim = (
            mem.vectorizer.transform([VISIBLE[uid]]) @ mem.text.T
        ).toarray().ravel() ** 4
        affinity = 0.75 * text_sim / max(text_sim.sum(), 1e-12) + 0.25 / len(text_sim)
        prior_scores = affinity @ mem.positives
        order = np.argsort(-prior_scores, kind="stable")
        preds[uid]["text_memory_only"] = [
            int(representatives[g]) for g in mem.aliases[order] if g in representatives
        ][:20]
    path = OUT / "hybrid-predictions.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(preds, separators=(",", ":")))
    tmp.replace(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["fit", "predict"])
    run(p.parse_args().step)
