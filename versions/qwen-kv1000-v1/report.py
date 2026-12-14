"""Reproduce the official macro Recall@10 at all requested prefix lengths."""

import csv
import json
import sys
from pathlib import Path

import numpy as np


def main(root):
    base = root / "results/qwen-readout200-v1"
    out = root / "results/qwen-kv1000-v1"
    cases = json.loads((root / "qwen-sweep-v3/qwen.json").read_text())
    cuts = (200, 300, 400, 500, 1000)
    scores, hits = [], []
    for i, c in enumerate(cases):
        name = f"{i:03d}.npz"
        with np.load(out / "prompts" / name) as f, np.load(base / "kv" / name) as old:
            j = old["names"].tolist().index("kv/uniform")
            assert int(f["index"]) == i and f["targets"].tolist() == list(c["labels"])
            assert len(np.unique(f["keys"], axis=0)) == 1000 and f["lists"].shape == (
                1000,
                10,
            )
            assert np.array_equal(f["lists"][:200], old["lists"][j])
            assert np.array_equal(f["hits"][:200], old["hits"][j])
            h = np.stack([f["hits"][:k].any(0) for k in cuts])
            assert np.all(h[:-1] <= h[1:])
            scores.append(h.mean(1))
            hits.append(h.sum(1))
    scores = np.stack(scores)
    hits = np.stack(hits)
    tasks = np.array([c["task"] for c in cases])
    by = {t: scores[tasks == t].mean(0) for t in sorted(set(tasks))}
    rows = []
    for task, s in [("macro", np.mean(list(by.values()), 0)), *by.items()]:
        ix = np.arange(len(cases)) if task == "macro" else np.flatnonzero(tasks == task)
        for n, b in enumerate(cuts):
            rows.append(
                dict(
                    task=task,
                    lists=b,
                    prompts=len(ix),
                    targets=sum(len(cases[i]["labels"]) for i in ix),
                    hits=int(hits[ix, n].sum()),
                    macro_or_task_recall10=round(100 * s[n], 6),
                )
            )
    with (base / "recall10.csv").open() as f:
        for r in csv.DictReader(f):
            if r["method"] == "kv/uniform":
                first = next(
                    x for x in rows if x["task"] == r["task"] and x["lists"] == 200
                )
                assert (
                    first["hits"] == int(r["hits200"])
                    and abs(
                        first["macro_or_task_recall10"] - float(r["recall10_all200"])
                    )
                    < 1e-6
                )
    with (out / "recall10.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("VERIFIED", len(cases), "prompts, all first 200 unchanged", flush=True)
    for row in rows[: len(cuts)]:
        print(row, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
