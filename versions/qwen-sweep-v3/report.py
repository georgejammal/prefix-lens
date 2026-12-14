"""Summarize completed checkpoints without reloading any model weights."""

import csv
import json

import numpy as np

from design import CAPS, SELECTORS
from run import HERE, REPORT, SAVE, atomic_json, commit, fingerprint


def rows(names):
    yield ("vanilla", 0, "1", "none", "original", 7)
    for arm, lag, k, omitted in names:
        for method in SELECTORS:
            for cap in CAPS:
                yield (str(arm), int(lag), str(k), str(omitted), method, cap)


def aggregate(save, dest, cases, sig):
    dest.mkdir(parents=True, exist_ok=True)
    stats, winners, targets, lengths, sizes, times = [], [], [], [], [], []
    names = None
    for i, case in enumerate(cases):
        with np.load(save / f"{i:03d}.npz") as a:
            assert str(a["signature"]) == sig and int(a["index"]) == i
            assert str(a["item"]) == case["item"] and a["targets"].tolist() == list(
                case["labels"]
            )
            if names is None:
                names = a["names"]
                grid = list(rows(names))
                assert len(grid) == len(set(grid)) == 3253
                counts = np.zeros((len(grid), 4, 6), np.int64)
            assert np.array_equal(a["names"], names)
            t = len(case["labels"])
            stats.append(np.vstack([a["vanilla"], a["best"].reshape(-1, t)]))
            winners.append(
                np.vstack([a["ranks"][:7].argmin(0), a["winners"].reshape(-1, t)])
            )
            targets.extend(
                (i, case["task"], case["item"], target) for target in case["labels"]
            )
            lengths.append(np.r_[7, a["actual"].ravel()])
            sizes.append(
                np.r_[
                    7, np.repeat((a["pools"] >= 0).sum(1), len(SELECTORS) * len(CAPS))
                ]
            )
            times.append(np.r_[a["seconds"], len(a["recipes"])])
            # Histograms of selected families and arities at each list cutoff.
            tag = a["family"] * 6 + (a["recipes"] >= 0).sum(1) - 1
            order = a["orders"].reshape(-1, 100)
            bins = (
                np.where(order >= 0, tag[order], 24)
                + 25 * np.arange(len(order))[:, None]
            )
            counts[0, 0, 0] += 7
            for c, cap in enumerate(CAPS):
                h = np.bincount(bins[:, :cap].ravel(), minlength=len(order) * 25)
                counts[1 + c :: 4] += h.reshape(-1, 25)[:, :24].reshape(-1, 4, 6)
    ranks = np.concatenate(stats, 1)
    actual, poolsize = np.stack(lengths, 1), np.stack(sizes, 1)
    assert np.array_equal(counts.sum((1, 2)), actual.sum(1))
    assert (ranks <= ranks[0]).all()
    commit(
        dest / "all-targets.npz",
        grid=np.array(grid),
        ranks=ranks,
        targets=np.array(targets),
        winners=np.concatenate(winners, 1).astype(np.int32),
        returned=actual.astype(np.int16),
        pool_size=poolsize.astype(np.int16),
        selected_counts=counts,
        timing=np.array(times),
        signature=sig,
    )
    offsets = np.cumsum([0] + [len(x["labels"]) for x in cases])
    tasks = np.array([case["task"] for case in cases])
    labels = sorted(set(tasks))
    tag = np.array([r[1] for r in targets])
    cohort = [(task, tag == task) for task in labels] + [
        ("macro", np.ones(len(tag), bool))
    ]
    table = []
    for cutoff in (1, 5, 10, 20):
        hits = (ranks <= cutoff).astype(np.int32)
        prompts = np.add.reduceat(hits, offsets[:-1], axis=1) / np.diff(offsets)
        by_task = np.stack([prompts[:, tasks == task].mean(1) for task in labels], 1)
        table.append(100 * np.column_stack([by_task, by_task.mean(1)]))
    fields = ["arm", "max_lag", "k", "removed", "selector", "cap"]
    keys = {x: i for i, x in enumerate(grid)}
    contrasts = [("vs_vanilla", 0, i) for i in range(1, len(grid))]
    for i, (arm, j, k, drop, method, b) in enumerate(grid):
        if arm == "vanilla":
            continue
        if drop != "none":
            contrasts.append(("add_" + drop, i, keys[arm, j, k, "none", method, b]))
        if method != "uniform":
            contrasts.append(("vs_uniform", keys[arm, j, k, drop, "uniform", b], i))
        if b != 10:
            contrasts.append(
                (
                    "more_lists",
                    keys[arm, j, k, drop, method, CAPS[CAPS.index(b) - 1]],
                    i,
                )
            )
        if arm == "singles250":
            contrasts.append(
                ("allocation", keys["balanced200", j, k, drop, method, b], i)
            )
        if j > 2 and (arm, {3: 2, 5: 3, 8: 5}[j], k, drop, method, b) in keys:
            contrasts.append(
                ("lookback", keys[arm, {3: 2, 5: 3, 8: 5}[j], k, drop, method, b], i)
            )
        if k != "2" and (arm, j, "2", drop, method, b) in keys:
            contrasts.append(("vs_pairs", keys[arm, j, "2", drop, method, b], i))
    with (dest / "recall.csv.tmp").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "id",
                *fields,
                "task",
                "prompts",
                "targets",
                "mean_candidates",
                "mean_lists",
                "short_pools",
                "recall1",
                "recall5",
                "recall10",
                "recall20",
                "delta10_pp",
            ]
        )
        for c, (task, target_mask) in enumerate(cohort):
            ix = tasks == task if task != "macro" else np.ones(len(tasks), bool)
            pool_mean = poolsize[:, ix].mean(1)
            mean = actual[:, ix].mean(1)
            short = (actual[:, ix] < np.array([r[-1] for r in grid])[:, None]).sum(1)
            for i, row in enumerate(grid):
                w.writerow(
                    [
                        i,
                        *row,
                        task,
                        int(ix.sum()),
                        int(target_mask.sum()),
                        round(pool_mean[i], 4),
                        round(mean[i], 4),
                        short[i],
                        *[round(t[i, c], 6) for t in table],
                        round(table[2][i, c] - table[2][0, c], 6),
                    ]
                )
    with (dest / "paired-effects.csv.tmp").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "effect",
                "before_id",
                "after_id",
                "task",
                "recall10_before",
                "recall10_after",
                "gain_pp",
                "targets_rescued",
                "targets_lost",
            ]
        )
        left = np.array([x[1] for x in contrasts])
        right = np.array([x[2] for x in contrasts])
        delta = (ranks[right] <= 10).astype(np.int8) - (ranks[left] <= 10)
        for c, (task, ix) in enumerate(cohort):
            gained = (delta[:, ix] > 0).sum(1)
            lost = (delta[:, ix] < 0).sum(1)
            for e, (name, b, a) in enumerate(contrasts):
                w.writerow(
                    [
                        name,
                        b,
                        a,
                        task,
                        round(table[2][b, c], 6),
                        round(table[2][a, c], 6),
                        round(table[2][a, c] - table[2][b, c], 6),
                        gained[e],
                        lost[e],
                    ]
                )
    for name in ("recall.csv", "paired-effects.csv"):
        (dest / (name + ".tmp")).replace(dest / name)
    summary = {
        "signature": sig,
        "prompts": len(cases),
        "targets": len(targets),
        "settings": len(grid),
        "task_names": labels,
        "base_recall10": table[2][0].tolist(),
        "jobs": 2,
        "mean_unique_projections": float(np.mean(times, 0)[-1]),
        "best_descriptive_id": int(table[2][:, -1].argmax()),
        "best_descriptive_recall10": float(table[2][:, -1].max()),
    }
    atomic_json(dest / "complete.json", summary)
    print("REPORT", summary, flush=True)


if __name__ == "__main__":
    import fcntl

    with (REPORT / "summary.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (REPORT / "complete.json").is_file():
            print("Both shards already summarized.")
        elif all((REPORT / f"done-{s}.json").exists() for s in (0, 1)):
            aggregate(
                SAVE,
                REPORT,
                json.loads((HERE / "qwen.json").read_text()),
                fingerprint(),
            )
        else:
            print("Other shard pending. The last finisher will summarize.")
