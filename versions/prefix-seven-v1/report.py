"""Compare the seven-block draw with the frozen all-layer order on identical prompts."""

import csv, json, hashlib
from pathlib import Path
import numpy as np
from plan import BUDGET, draw, LAYERS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT / "outputs"
OUT = BASE / HERE.name
SIG = hashlib.sha256(
    (HERE / "evaluate.py").read_bytes() + (HERE / "plan.py").read_bytes()
).hexdigest()
TASKS = ["multihop", "multilingual", "typo", "association", "poetry"]
ARMS = [
    "same_layers_singles",
    "restricted_pairs",
    "all_layers_equal_unique",
    "all_layers_1000",
]


def summarize(kind):
    cases = json.loads((ROOT / f"work/readout-ablation-v2/{kind}.json").read_text())
    files = sorted((OUT / kind).glob("???.npz"))
    print(kind, len(files), "of", len(cases))
    prompts = []
    for path in files:
        i = int(path.stem)
        case = cases[i]
        expected, inv = draw(kind, case["length"], i)
        n = len(expected)
        assert n == min(49 * (case["length"] - 1), BUDGET)
        with (
            np.load(path) as z,
            np.load(BASE / f"kv-block-v1/{kind}/prompts" / path.name) as ref,
        ):
            assert str(z["signature"]) == SIG and int(z["index"]) == i
            assert (
                str(z["task"]) == str(ref["task"]) == case["task"]
                and str(z["item"]) == str(ref["item"]) == case["item"]
            )
            assert np.array_equal(z["ids"].ravel(), ref["ids"].ravel())
            assert np.array_equal(z["targets"], ref["targets"])
            assert z["layers"].tolist() == LAYERS[kind] and np.array_equal(
                z["coords"], expected
            )
            assert (
                np.array_equal(z["inverse"], inv)
                and len(np.unique(expected[inv], axis=0)) == n
            )
            assert np.all(expected[:, 2] > 0) and np.all(
                expected[:, 2] < case["length"]
            )
            assert np.isin(expected[:, :2], LAYERS[kind]).all()
            k = len(z["targets"])
            ranks = z["ranks"]
            assert (
                z["top10"].shape == (n, 10)
                and ranks.shape == (n, k)
                and z["single_ranks"].shape == (7, k)
            )
            assert ranks.min() >= 1 and np.array_equal(ranks.min(0), ranks[inv].min(0))
            all_ranks = ref["ranks"][0]
            assert str(ref["names"][0]) == "isolated" and all_ranks.shape == (1000, k)
            assert np.array_equal(z["single_ranks"].shape, (7, k))
            hit = (
                np.array(
                    [
                        a.min(0) <= 10
                        for a in (z["single_ranks"], ranks, all_ranks[:n], all_ranks)
                    ]
                ).mean(1)
                * 100
            )
            prompts.append(
                dict(
                    model=kind,
                    index=i,
                    task=case["task"],
                    item=case["item"],
                    length=case["length"],
                    unique=n,
                    **dict(zip(ARMS, hit)),
                )
            )
    if len(files) != len(cases):
        return []
    assert [p["index"] for p in prompts] == list(range(len(cases)))
    save(OUT / f"{kind}-items.csv", prompts)
    records = []
    draws = []
    rng = np.random.default_rng(20261212)
    for task in TASKS:
        rows = [p for p in prompts if p["task"] == task]
        matrix = np.array([[p[a] for a in ARMS] for p in rows])
        samples = matrix[rng.integers(len(rows), size=(10000, len(rows)))].mean(1)
        draws.append(samples)
        records.append(record(kind, task, rows, matrix.mean(0), samples))
    records.append(
        record(
            kind,
            "macro",
            prompts,
            np.mean([[p[a] for a in ARMS] for p in records], axis=0),
            np.mean(draws, axis=0),
        )
    )
    assert np.isclose(records[-1][ARMS[3]], 87.545966 if kind == "qwen" else 79.286031)
    print(kind, [(k, round(records[-1][k], 3)) for k in ARMS])
    return records


def record(model, task, rows, avg, draws):
    unique = [r["unique"] for r in rows]
    result = dict(
        model=model,
        task=task,
        prompts=len(rows),
        mean_unique=np.mean(unique),
        median_unique=np.median(unique),
        under_1000=sum(x < 1000 for x in unique),
        **dict(zip(ARMS, avg)),
    )
    for arm, idx in [("equal_unique", 2), ("original", 3)]:
        lo, hi = np.percentile(draws[:, 1] - draws[:, idx], [2.5, 97.5])
        result.update(
            {
                f"delta_vs_{arm}_pp": avg[1] - avg[idx],
                f"{arm}_lower95": lo,
                f"{arm}_upper95": hi,
            }
        )
    return result


def save(path, rows):
    with path.open("w") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    results = summarize("qwen") + summarize("olmo")
    if results:
        save(OUT / "recall10.csv", results)
