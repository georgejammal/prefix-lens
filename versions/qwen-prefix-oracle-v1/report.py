"""Summarize exhaustive per-candidate hits and verify an attainable 100-list oracle."""

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/qwen-prefix-oracle-v1"
BASE = ROOT / "outputs/qwen-prefix100-v1"


def summarize():
    cases = json.loads((ROOT / "work/qwen-sweep-v3/qwen.json").read_text())
    assert len(cases) == 329 and sum(len(c["labels"]) for c in cases) == 526
    rows = []
    records = {}
    overlap = mismatches = 0
    signatures = set()
    for i, case in enumerate(cases):
        with np.load(OUT / "prompts" / f"{i:03d}.npz") as f:
            assert (
                int(f["index"]) == i
                and str(f["item"]) == case["item"]
                and str(f["task"]) == case["task"]
            )
            assert (
                f["targets"].tolist() == list(case["labels"])
                and len(case["labels"]) <= 4
            )
            bank, hits = f["bank"], f["hits"]
            signatures.add(str(f["signature"]))
            overlap += int(f["overlap"])
            mismatches += len(f["mismatches"])
        assert hits.shape == (10000, len(case["labels"])) and hits.dtype == bool
        assert np.unique(bank, axis=0).shape == (10000, 2)
        assert np.array_equal(bank[:7, 0], np.arange(8, 57, 8)) and np.all(
            bank[:7, 1] == -1
        )
        for cap in (200, 1000, 10000):
            for branch in ("singles", "singles_and_pairs"):
                ids = np.arange(cap)
                if branch == "singles":
                    ids = ids[bank[:cap, 1] == -1]
                h = hits[ids]
                union = h.any(0)
                witnesses = ids[np.argmax(h, axis=0)[union]]
                # Construct 100 actual lists while retaining the seven vanilla anchors.
                chosen = list(dict.fromkeys([*range(7), *witnesses, *ids]))[:100]
                # Some banks have fewer than 100 single states. Return up to 100.
                assert len(chosen) <= 100 and np.array_equal(hits[chosen].any(0), union)
                assert branch == "singles" or len(chosen) == 100
                records.setdefault((cap, branch), []).append((case["task"], union))
    assert len(signatures) == 1
    for (cap, branch), values in records.items():
        tasks = sorted({v[0] for v in values})
        means = {t: np.mean([h.mean() for k, h in values if k == t]) for t in tasks}
        for task in ["macro", *tasks]:
            rows_to_use = [h for t, h in values if task == "macro" or t == task]
            rows.append(
                dict(
                    candidates=cap,
                    family=branch,
                    task=task,
                    prompts=len(rows_to_use),
                    targets=sum(map(len, rows_to_use)),
                    hits=sum(int(h.sum()) for h in rows_to_use),
                    recall10=round(
                        100
                        * (
                            np.mean(list(means.values()))
                            if task == "macro"
                            else means[task]
                        ),
                        6,
                    ),
                )
            )
    with (BASE / "recall10.csv").open() as f:
        for r in csv.DictReader(f):
            if r["window"] != "full":
                continue
            ref = next(
                x
                for x in rows
                if x["family"] == "singles_and_pairs"
                and x["candidates"] == int(r["candidate_pool"])
                and x["task"] == r["task"]
            )
            assert (
                ref["hits"] >= int(r["hits"])
                and ref["recall10"] >= float(r["recall10"]) - 1e-6
            )
    with (OUT / "exact-recall10.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(
        "Verified",
        len(cases) * 10000,
        "candidate evaluations;",
        overlap,
        "saved overlap rows;",
        mismatches,
        "candidate/target disagreements.",
    )
    for row in rows:
        if row["task"] == "macro" or (
            row["candidates"] == 10000 and row["family"] == "singles_and_pairs"
        ):
            print(row)


if __name__ == "__main__":
    summarize()
