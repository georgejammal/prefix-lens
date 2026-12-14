"""Aggregate official Recall@10 after both shards finish. Safe to invoke from both workers."""

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np


def report(folder, cases, reference):
    if not all((folder / f"done-{shard}.json").exists() for shard in (0, 1)):
        return False
    signatures = {
        json.loads((folder / f"done-{s}.json").read_text())["signature"] for s in (0, 1)
    }
    assert len(signatures) == 1
    sig = signatures.pop()
    rows, names, base, case_tasks = [], None, [], []
    target_keys = []
    for i, case in enumerate(cases):
        with np.load(folder / "prompts" / f"{i:03d}.npz") as f:
            assert str(f["signature"]) == sig and int(f["index"]) == i
            assert (
                f["targets"].tolist() == list(case["labels"])
                and str(f["item"]) == case["item"]
            )
            assert str(f["task"]) == case["task"]
            if names is None:
                names = f["names"].tolist()
            assert names == f["names"].tolist() and len(names) == 16
            chosen = f["chosen"]
            assert chosen.shape == (16, 100) and all(
                len(np.unique(x)) == 100 for x in chosen
            )
            assert np.all(chosen[:, :7] == chosen[0, :7])
            hits = f["hits"][chosen]
            base.extend(hits[0, :7].any(0))
            rows.append(hits.any(1))
            target_keys.extend(
                (str(i), case["task"], case["item"], t) for t in case["labels"]
            )
            case_tasks.append(case["task"])
    with np.load(reference) as a:
        assert np.array_equal(a["targets"], target_keys)
        reference_hits = a["ranks"][0] <= 10
    mismatch = int(np.count_nonzero(reference_hits != base))
    study = np.stack([hit.mean(1) for hit in rows])
    path = folder / "recall10.csv"
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tasks = np.array(case_tasks)
    with tmp.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            (
                "window",
                "candidate_pool",
                "selector",
                "projections",
                "lists",
                "task",
                "prompts",
                "targets",
                "hits",
                "recall10",
            )
        )
        for n, name in enumerate(names):
            task_means = [study[tasks == task, n].mean() for task in sorted(set(tasks))]
            for task in ["macro", *sorted(set(tasks))]:
                ix = (
                    np.arange(len(rows))
                    if task == "macro"
                    else np.flatnonzero(tasks == task)
                )
                score = np.mean(task_means) if task == "macro" else study[ix, n].mean()
                writer.writerow(
                    (
                        *name.split("/"),
                        100,
                        100,
                        task,
                        len(ix),
                        sum(rows[i].shape[1] for i in ix),
                        sum(int(rows[i][n].sum()) for i in ix),
                        round(100 * score, 6),
                    )
                )
    tmp.replace(path)
    print(
        "GRADED",
        path,
        "previous vanilla target-hit discrepancies",
        mismatch,
        flush=True,
    )
    return True


if __name__ == "__main__":
    root = Path(sys.argv[1])
    report(
        root / "results/qwen-prefix100-v1",
        json.loads((root / "qwen-sweep-v3/qwen.json").read_text()),
        root / "results/qwen-sweep-v3/all-targets.npz",
    )
