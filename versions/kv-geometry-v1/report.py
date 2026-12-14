"""Verify the saved readouts and compute the five-task macro Recall@10 and paired CIs."""

from pathlib import Path
from collections import defaultdict
import csv, hashlib, json, sys
import numpy as np
from geometry import bank, draw, COLUMNS

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "outputs" / HERE.name
SIG = hashlib.sha256(
    b"".join((HERE / p).read_bytes() for p in ["geometry.py", "engine.py"])
).hexdigest()
MODELS = ("qwen", "olmo")


def save(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def digest(model, partial=False):
    n, blocks = (
        (63, list(range(3, 63, 4))) if model == "qwen" else (31, list(range(31)))
    )
    cases = json.loads(
        (HERE.parent / "readout-ablation-v2" / f"{model}.json").read_text()
    )
    root = OUT / model
    files = sorted((root / "prompts").glob("*.npz"))
    assert partial or len(files) == len(cases)
    if not files:
        return []
    groups = defaultdict(list)
    targets = []
    checks = []
    for path in files:
        i = int(path.stem)
        case = cases[i]
        with np.load(path, allow_pickle=False) as data:
            assert str(data["item"]) == case["item"] and int(data["index"]) == i
            assert (
                str(data["task"]) == case["task"] and data["ids"].size == case["length"]
            )
            assert str(data["signature"]) == SIG and tuple(data["columns"]) == COLUMNS
            names = data["names"].tolist()
            keys = data["targets"].tolist()
            R = data["ranks"]
            I = data["indices"]
            C = data["coords"]
            ref = data["reference"] <= 10
            assert (
                R.shape == (len(C), len(keys))
                and I.shape == (43, 1000)
                and R.min() >= 1
            )
            if not partial:
                arms = draw(n, blocks, case["length"], i)
                assert names == list(arms)
                coord, idx = bank(arms)
                assert np.array_equal(C, coord) and np.array_equal(I, idx)
            valid = I >= 0
            counts = valid.sum(1)
            assert np.array_equal(I[0], np.arange(1000))
            assert np.all(counts > 0)
            test = R[np.maximum(0, I)]
            test[~valid] = np.iinfo(test.dtype).max
            best = test.min(1)
            found = best <= 10
            matched = np.logical_or.accumulate(test[0] <= 10, 0)[counts - 1]
            assert np.all(found[0] == matched[0])
            groups[case["task"]].append((found, matched, counts, ref.any(0)))
            checks.append(
                dict(
                    index=i,
                    task=case["task"],
                    pairs=len(C),
                    target_decisions=ref.size,
                    pair_drift=int((ref != (R[:1000] <= 10)).sum()),
                    target_drift=int((ref.any(0) != found[0]).sum()),
                    min_cosine=float(data["min_cosine"]),
                    max_prob_error=float(data["max_prob_error"]),
                    distinct_writes=int(data["right_count"]),
                    zero_writes=int(data["zero_right"]),
                )
            )
            if not partial:
                winner = test.argmin(1)
                for a, name in enumerate(names):
                    for b, key in enumerate(keys):
                        row = dict(
                            model=model,
                            index=i,
                            item=case["item"],
                            task=case["task"],
                            target=key,
                            method=name,
                            readouts=counts[a],
                            best_rank=best[a, b],
                            hit=int(found[a, b]),
                            matched_baseline_hit=int(matched[a, b]),
                            best_readout=winner[a, b],
                        )
                        row.update(zip(COLUMNS, C[I[a, winner[a, b]]]))
                        targets.append(row)
    print(
        model,
        "prompts",
        len(files),
        "drift at decision and target level",
        sum(c["pair_drift"] for c in checks),
        sum(c["target_drift"] for c in checks),
        "minimum cosine",
        min(c["min_cosine"] for c in checks),
    )
    if not partial:
        assert len(groups) == 5 and len(targets) == len(names) * (
            526 if model == "qwen" else 286
        )
        save(root / "target-ranks.csv", targets)
        save(root / "audit.csv", checks)
    rng = np.random.default_rng(72024149)
    tasks = sorted(groups)
    means, draws = {}, {}
    nt = len(names)
    for task in tasks:
        g = groups[task]
        scores = 100 * np.array(
            [np.r_[a.mean(1), b.mean(1), r.mean()] for a, b, _, r in g]
        )
        means[task] = scores.mean(0)
        weights = rng.multinomial(
            len(g), np.ones(len(g)) / len(g), size=10000 if not partial else 100
        )
        draws[task] = (weights / len(g)) @ scores
    means["macro"] = np.mean(list(means.values()), 0)
    draws["macro"] = np.mean(list(draws.values()), 0)
    summary = []

    def rnd(x):
        return round(float(x), 6)

    for task in ["macro", *tasks]:
        g = sum(groups.values(), []) if task == "macro" else groups[task]
        found = np.concatenate([a for a, *_ in g], 1)
        counts = np.array([c for _, _, c, _ in g])
        avg = means[task]
        sample = draws[task]
        intervals = np.percentile(sample[:, :nt], [2.5, 97.5], axis=0)
        delta = sample[:, :nt] - sample[:, 0, None]
        ci = np.percentile(delta, [2.5, 97.5], axis=0)
        ci_match = np.percentile(
            sample[:, :nt] - sample[:, nt : 2 * nt], [2.5, 97.5], axis=0
        )
        # A simultaneous bootstrap band across every variant, with the same prompts in each arm.
        width = np.percentile(np.max(abs(delta - (avg[:nt] - avg[0])), axis=1), 95)
        for j, name in enumerate(names):
            d = avg[j] - avg[0]
            summary.append(
                dict(
                    model=model,
                    task=task,
                    method=name,
                    prompts=len(g),
                    targets=found.shape[1],
                    hits=int(found[j].sum()),
                    recall10=rnd(avg[j]),
                    delta_pp=rnd(d),
                    gained=int((found[j] & ~found[0]).sum()),
                    lost=int((found[0] & ~found[j]).sum()),
                    recall_low=rnd(intervals[0, j]),
                    recall_high=rnd(intervals[1, j]),
                    delta_low=rnd(ci[0, j]),
                    delta_high=rnd(ci[1, j]),
                    simultaneous_low=rnd(d - width) if j else 0,
                    simultaneous_high=rnd(d + width) if j else 0,
                    readouts_mean=rnd(counts[:, j].mean()),
                    readouts_min=int(counts[:, j].min()),
                    readouts_max=int(counts[:, j].max()),
                    matched_baseline=rnd(avg[nt + j]),
                    matched_delta=rnd(avg[j] - avg[nt + j]),
                    matched_delta_low=rnd(ci_match[0, j]),
                    matched_delta_high=rnd(ci_match[1, j]),
                    archived=rnd(avg[-1]),
                )
            )
    if not partial:
        assert (
            abs(means["macro"][-1] - (87.545966 if model == "qwen" else 79.286031))
            < 0.00001
        )
        save(root / "recall10.csv", summary)
    for r in sorted(summary[:nt], key=lambda r: -r["recall10"])[:6]:
        print(r["method"], r["recall10"], r["delta_pp"], r["gained"], r["lost"])
    return summary


if __name__ == "__main__":
    partial = "--partial" in sys.argv
    rows = []
    for model in MODELS:
        rows.extend(digest(model, partial))
    if rows and not partial:
        save(OUT / "recall10.csv", rows)
        save(OUT / "macro.csv", [r for r in rows if r["task"] == "macro"])
