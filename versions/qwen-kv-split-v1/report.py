"""Paired coverage on Qwen with the original ordering and alternative list splits."""

import csv
import io
import json
import tarfile
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUTS = HERE.parents[1] / "outputs"
OUT = OUTPUTS / HERE.name
CASES = json.loads((HERE.parent / "qwen-sweep-v3/qwen.json").read_text())
ANCHORS = [8, 16, 24, 32, 40, 48, 56]


def read_records(path):
    records = {}
    with tarfile.open(path) as archive:
        for member in archive:
            if not member.name.endswith(".npz"):
                continue
            with np.load(io.BytesIO(archive.extractfile(member).read())) as z:
                i = int(z["index"])
                assert i not in records and str(z["item"]) == CASES[i]["item"]
                assert z["targets"].tolist() == list(CASES[i]["labels"])
                assert z["lists"].shape == (len(z["hits"]), 10)
                assert z["hits"].shape[1] == len(CASES[i]["labels"])
                records[i] = {k: z[k] for k in z.files if k != "lists"}
    assert sorted(records) == list(range(len(CASES)))
    return records


def plans(i, base, extra):
    # All variants share the same target-blind draw of pairs. The seven
    # current layers are eligible as the left side even in pairs-only.
    keys = np.concatenate([base["keys"][7:], extra["extra_pair_keys"]])
    layers = extra["write_layers"]
    length = len(CASES[i]["ids"]) - 1
    shape = (63, 15, length)
    size = int(np.prod(shape))
    draw = np.random.default_rng(2026121207 + i).choice(
        size, min(size, 10000), replace=False
    )
    a, b, lag = np.unravel_index(draw[:1000], shape)
    assert np.array_equal(keys, np.column_stack([a, layers[b], lag + 1]))
    assert np.array_equal(base["keys"][:7, 0], ANCHORS)
    assert np.array_equal(extra["current_layers"], np.setdiff1d(np.arange(63), ANCHORS))
    old, new = base["hits"], extra["hits"]
    pairs = np.concatenate([old[7:], new[:7]])
    current = np.empty((63, pairs.shape[1]), dtype=bool)
    current[ANCHORS] = old[:7]
    current[extra["current_layers"]] = new[7:63]
    writes = new[63:]
    assert len(writes) == 15 * length
    yield "7 current + 993 pairs", old[:7], pairs[:993]
    yield "993 pairs", current[:0], pairs[:993]
    yield "1000 pairs", current[:0], pairs
    yield "500 pairs", current[:0], pairs[:500]
    yield "63 current + 937 pairs", current, pairs[:937]
    # Largest fixed budget with a true half-and-half split using only current states.
    yield "63 current + 63 pairs", current, pairs[:63]
    yield "126 pairs", current[:0], pairs[:126]
    for source, pool in [
        ("current", current),
        ("attention", writes),
        ("pooled", np.concatenate([current, writes])),
    ]:
        # Sample unique singletons before repeating. Reusing cached lists
        # for any remaining slots has exactly the same any-list recall.
        perm = np.random.default_rng(2026121300 + i).permutation(len(pool))
        singles = pool[perm[:500]]
        yield f"500 {source} slots + 500 pairs", singles, pairs[:500]
        if source != "current":
            yield (
                f"up to 500 {source}, fill with pairs",
                singles,
                pairs[: 1000 - len(singles)],
            )


def main():
    base = read_records(OUTPUTS / "qwen-kv1000-v1/uniform-kv-predictions.tar.gz")
    extra = read_records(OUT / "extra.tar.gz")
    rows = defaultdict(list)
    for i, case in enumerate(CASES):
        reference = base[i]["hits"].any(0)
        for label, singles, pairs in plans(i, base[i], extra[i]):
            found = singles.any(0) | pairs.any(0)
            rows[label].append(
                (case["task"], len(singles), len(pairs), found, reference)
            )

    report = []
    for label, results in rows.items():
        tasks = np.array([r[0] for r in results])
        scores = np.array([r[3].mean() for r in results])
        by_task = {k: scores[tasks == k].mean() for k in sorted(set(tasks))}
        for name, score in [
            ("macro", np.mean(list(by_task.values()))),
            *by_task.items(),
        ]:
            selected = [r for r in results if name == "macro" or r[0] == name]
            hit = np.concatenate([r[3] for r in selected])
            ref = np.concatenate([r[4] for r in selected])
            report.append(
                dict(
                    method=label,
                    task=name,
                    prompts=len(selected),
                    targets=len(hit),
                    recall10=round(100 * score, 6),
                    hits=int(hit.sum()),
                    gained_vs_original=int((hit & ~ref).sum()),
                    lost_vs_original=int((ref & ~hit).sum()),
                    mean_distinct_singles=round(np.mean([r[1] for r in selected]), 3),
                    mean_distinct_pairs=round(np.mean([r[2] for r in selected]), 3),
                )
            )
    assert len(CASES) == 329 and report[0]["targets"] == 526
    assert report[0]["recall10"] == 87.545966 and report[0]["hits"] == 467
    with (OUT / "recall10.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=report[0].keys())
        writer.writeheader()
        writer.writerows(report)
    for row in report:
        if row["task"] == "macro":
            print(
                row["method"],
                row["recall10"],
                row["hits"],
                row["gained_vs_original"],
                row["lost_vs_original"],
                row["mean_distinct_singles"],
                row["mean_distinct_pairs"],
            )


if __name__ == "__main__":
    main()
