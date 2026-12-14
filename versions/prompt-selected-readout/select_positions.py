"""Choose a single recipe for each visible prompt before scoring any test labels."""

from collections import Counter
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import argparse
import json
import unicodedata
import numpy as np


def grams(text):
    text = " " + " ".join(unicodedata.normalize("NFKC", text).casefold().split()) + " "
    return Counter(text[i : i + n] for n in (3, 4, 5) for i in range(len(text) - n + 1))


def text_weights(train, test, prior):
    fit = [grams(row["text"]) for row in train]
    documents = Counter(gram for doc in fit for gram in doc)
    vocabulary = {g: i for i, g in enumerate(sorted(documents))}
    idf = (
        np.log((1 + len(fit)) / (np.array([documents[g] for g in vocabulary]) + 1)) + 1
    )

    def vectors(rows):
        matrix = np.zeros((len(rows), len(vocabulary)), dtype=np.float32)
        for i, doc in enumerate(rows):
            for g, count in doc.items():
                if g in vocabulary:
                    matrix[i, vocabulary[g]] = 1 + np.log(count)
        matrix *= idf
        return matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-9)

    sims = np.clip(vectors([grams(x["text"]) for x in test]) @ vectors(fit).T, 0, 1)
    local = sims**4
    total = local.sum(axis=1, keepdims=True)
    local = np.divide(
        local, total, out=np.broadcast_to(prior, local.shape).copy(), where=total > 0
    )
    return 0.75 * local + 0.25 * prior


def blur(array, axis, sigma):
    width = int(2.5 * sigma + 0.5)
    weights = np.exp(-0.5 * (np.arange(-width, width + 1) / sigma) ** 2)
    pad = [(0, 0)] * array.ndim
    pad[axis] = (width, width)
    padded = np.pad(array, pad)
    out = np.zeros_like(array)
    for offset, w in enumerate(weights / weights.sum()):
        slices = [slice(None)] * array.ndim
        slices[axis] = slice(offset, offset + array.shape[axis])
        out += w * padded[tuple(slices)]
    return out


def select(run, fitdir, destination):
    visible = (run / "visible-prompts.json").read_bytes()
    rows = json.loads(visible)
    assert all(set(x) == {"uid", "text"} for part in rows.values() for x in part)
    index = json.loads((run / "cache-index.json").read_text())["fit"]
    fit_keys = [tuple(k) for k in json.loads((fitdir / "fit-keys.json").read_text())]
    train_by_key = {tuple(index[x["uid"]]): x for x in rows["fit"]}
    fit = [train_by_key[k] for k in fit_keys]
    assert len(fit) == len(train_by_key) == len(set(fit_keys)) == 80
    test = rows["released"] + rows["fresh"]
    assert len(test) == len(set(x["uid"] for x in test)) == 389
    counts = Counter(k[0] for k in fit_keys)
    prior = np.array(
        [1 / (len(counts) * counts[task]) for task, _ in fit_keys], dtype=np.float32
    )
    weights = text_weights(fit, test, prior)
    assert np.allclose(weights.sum(1), 1) and (weights >= 0).all()
    expected_pairs = [(a, b) for a, b in combinations(range(63), 2) if b - a >= 2]
    with np.load(fitdir / "fit-real.npz") as data:
        owner = data["owners"]
        single_hits = data["hits"]
    prompt_mean = np.eye(80, dtype=np.float32)[owner]
    assert (prompt_mean.sum(0) > 0).all()
    prompt_mean /= prompt_mean.sum(0)
    single = single_hits.astype(np.float32) @ prompt_mean
    single_smoothed = blur(single, 0, 1.5) / blur(np.ones((63, 1), np.float32), 0, 1.5)
    blocks = []
    for start in range(0, len(expected_pairs), 64):
        with np.load(fitdir / "fit-blocks" / f"{start:04}.npz") as data:
            assert np.array_equal(data["pairs"], expected_pairs[start : start + 64])
            blocks.append(data["hits"].astype(np.float32) @ prompt_mean)
    pair = np.concatenate(blocks)
    assert pair.shape == (1891, 10, 80)
    left, right = np.array(expected_pairs).T
    full = np.zeros((63, 63, 10, 80), np.float32)
    mask = np.zeros((63, 63, 10, 1), np.float32)
    full[left, right] = pair
    mask[left, right] = 1
    for axis, sigma in [(0, 1.5), (1, 1.5), (2, 1.0)]:
        full = blur(full, axis, sigma)
        mask = blur(mask, axis, sigma)
    smoothed = (full[left, right] / mask[left, right]).reshape(-1, 80)
    pair = pair.reshape(-1, 80)

    def recipes(pair_ids, single_ids):
        positions = []
        for p, s in zip(pair_ids, single_ids):
            a, b = expected_pairs[p // 10]
            positions.append(([a, b, int(p % 10 + 1)], [int(s), int(s), 0]))
        return positions

    conditional = recipes(
        (weights @ smoothed.T).argmax(1), (weights @ single_smoothed.T).argmax(1)
    )
    fixed = recipes([np.argmax(pair @ prior)], [np.argmax(single @ prior)])[0]
    fixed_smoothed = recipes(
        [np.argmax(smoothed @ prior)], [np.argmax(single_smoothed @ prior)]
    )[0]
    selections = {}
    for item, (p, s) in zip(test, conditional):
        selections[item["uid"]] = {
            "prompt_pair": p,
            "prompt_layer": s,
            "fixed_pair": fixed[0],
            "fixed_layer": fixed[1],
            "smoothed_fixed_pair": fixed_smoothed[0],
            "smoothed_fixed_layer": fixed_smoothed[1],
        }
    record = {"visible_sha256": sha256(visible).hexdigest(), "choices": selections}
    destination.write_text(json.dumps(record, sort_keys=True))
    for k in selections[test[0]["uid"]]:
        print(k, Counter(tuple(x[k]) for x in selections.values()).most_common(5))
    print("Frozen choices SHA-256", sha256(destination.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("fitdir", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    select(args.run, args.fitdir, args.destination)
