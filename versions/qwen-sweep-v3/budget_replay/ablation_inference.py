"""Matched Qwen depth/time ablations from the frozen per-prompt scores."""

import csv
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from replay import BUDGET, CACHE, SOURCE, replay_one

LOOKBACKS = (2, 3, 5, 8)
ARITIES = ("2", "3", "4", "5", "6", "mixed")
MIX_COUNTS = tuple(range(0, 181, 30))


def greedy_hit(ids, priority, top, hits):
    """Freeze the 100 output lists with the sweep's same top-ten ID rule."""
    ordered = np.r_[ids[:7], ids[7:][np.argsort(priority[ids[7:]])]]
    _, words = np.unique(top[ordered], return_inverse=True)
    words = words.reshape(len(ids), 10)
    seen = np.zeros(words.max() + 1, dtype=bool)
    seen[words[:7].ravel()] = True
    chosen = np.zeros(len(ids), dtype=bool)
    chosen[:7] = True
    for _ in range(7, 100):
        gain = 10 - seen[words].sum(axis=1)
        gain[chosen] = -1
        pick = gain.argmax()
        seen[words[pick]] = True
        chosen[pick] = True
    return np.bitwise_or.reduce(hits[ordered[chosen]])


def main():
    with np.load(SOURCE) as source:
        base, targets, signature = (
            source["ranks"],
            source["targets"],
            str(source["signature"]),
        )
    with np.load(BUDGET / "scores.npz") as summary:
        settings, expected = summary["settings"], summary["coverage"]
    indices = {tuple(cfg): i for i, cfg in enumerate(settings)}
    group = [
        indices["singles250", str(j), k, "none"] for j in LOOKBACKS for k in ARITIES
    ]
    banks = [indices["single", "8", "1", "none"]] + [
        indices[f, "8", "3", "none"] for f in ["layer", "time", "joint"]
    ]
    labels = [f"j={j},k={k}" for j in LOOKBACKS for k in ARITIES] + [
        f"triplet_candidates={m}" for m in MIX_COUNTS
    ]
    prompts = targets[:, 0].astype(int)
    tasks = targets[:, 1]

    def one(i):
        _, covered = replay_one(i, base[1:, prompts == i] <= 10, signature)
        with np.load(CACHE / f"{i:03d}.npz") as a:
            p, top, r, seed = [a[key] for key in ("pools", "top10", "ranks", "seed")]
        hits = np.asarray((r <= 10) @ (1 << np.arange(r.shape[1])), dtype=np.uint8)
        priority = np.random.default_rng(int(seed)).permutation(len(top))
        singles, *families = [p[row][p[row] >= 0] for row in banks]
        ratios = []
        for m in MIX_COUNTS:
            ids = np.concatenate(
                [singles[: 200 - m]] + [f[7 : 7 + m // 3] for f in families]
            )
            assert len(ids) == len(np.unique(ids)) == 200
            ratios.append(greedy_hit(ids, priority, top, hits))
        assert ratios[0] == covered[banks[0], 19, 9]
        return (
            np.r_[covered[group, 19, 9], ratios][:, None] & (1 << np.arange(r.shape[1]))
        ) > 0

    with ThreadPoolExecutor(4) as workers:
        raw = np.concatenate(list(workers.map(one, range(329))), axis=1)
    ids, offsets, sizes = np.unique(prompts, return_index=True, return_counts=True)
    assert np.array_equal(ids, np.arange(329))
    task_ids = tasks[offsets]
    hit = np.add.reduceat(raw.astype(float), offsets, axis=1) / sizes
    slugs = sorted(set(task_ids))
    parts = {t: hit[:, task_ids == t] for t in slugs}
    scores = {t: values.mean(1) * 100 for t, values in parts.items()}
    macro = np.mean(list(scores.values()), axis=0)
    np.testing.assert_allclose(macro[: len(group)], expected[group, 19, 9], atol=1e-8)
    out = BUDGET
    with (out / "lookback-mixture-ablations.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["setting", *slugs, "macro_recall10"])
        for i, label in enumerate(labels):
            w.writerow(
                [label, *[round(scores[t][i], 6) for t in slugs], round(macro[i], 6)]
            )
    rng = np.random.default_rng(982741)
    boots = {}
    for t in slugs:
        n = parts[t].shape[1]
        w = rng.multinomial(n, np.full(n, 1 / n), 10000)
        boots[t] = parts[t] @ w.T / n
    macro_boot = np.mean(list(boots.values()), axis=0) * 100
    print("task order", slugs)
    for i, label in enumerate(labels):
        if label.endswith(",k=3") or label.startswith("triplet_candidates="):
            print(label, round(macro[i], 3), [round(scores[t][i], 2) for t in slugs])
    contrasts = [("triplet_candidates=0", "j=8,k=3")]
    for k in ARITIES:
        for left, right in [(2, 8), (5, 8)]:
            contrasts.append((f"j={left},k={k}", f"j={right},k={k}"))
    for j in LOOKBACKS:
        for k in ARITIES:
            if k != "3":
                contrasts.append((f"j={j},k={k}", f"j={j},k=3"))
    for m in MIX_COUNTS[1:]:
        contrasts.append(("triplet_candidates=0", f"triplet_candidates={m}"))
    with (out / "lookback-mixture-paired.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "before",
                "after",
                "change_pp",
                "ci95_low",
                "ci95_high",
                "targets_gained",
                "targets_lost",
                *slugs,
            ]
        )
        for left, right in contrasts:
            a, b = map(labels.index, (left, right))
            ci = np.quantile(macro_boot[b] - macro_boot[a], [0.025, 0.975])
            diff = macro[b] - macro[a]
            line = [
                left,
                right,
                round(diff, 4),
                *[round(v, 4) for v in ci],
                int((raw[b] & ~raw[a]).sum()),
                int((~raw[b] & raw[a]).sum()),
                *[round(scores[t][b] - scores[t][a], 3) for t in slugs],
            ]
            w.writerow(line)
            if right == "j=8,k=3" or right.startswith("triplet_candidates="):
                print(line)


if __name__ == "__main__":
    main()
