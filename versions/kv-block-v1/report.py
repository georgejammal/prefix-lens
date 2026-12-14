"""Paired Recall@10, with prompts resampled within tasks and all methods kept together."""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "outputs" / HERE.name
ARMS = ("isolated", "residual_mlp", "marginal_mlp")


def write(path, records):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=records[0].keys())
        w.writeheader()
        w.writerows(records)


def summarize(model):
    cases = json.loads(
        (HERE.parent / "readout-ablation-v2" / f"{model}.json").read_text()
    )
    folder = OUT / model
    groups = defaultdict(list)
    targets, hashes, audit, changes = [], set(), [], []
    zero = np.zeros(3, dtype=int)
    no_zero_hits = []
    drift = matched_changes = nmatched = 0
    overall = []
    for i, case in enumerate(cases):
        with np.load(folder / "prompts" / f"{i:03d}.npz", allow_pickle=False) as z:
            assert (
                int(z["index"]) == i
                and str(z["item"]) == case["item"]
                and str(z["task"]) == case["task"]
            )
            assert tuple(z["names"]) == ARMS
            hashes.add(str(z["signature"]))
            rank, coord, names = z["ranks"], z["coords"], z["targets"]
            assert rank.shape == (3, 1000, len(names)) and z["top10"].shape == (
                3,
                1000,
                10,
            )
            assert coord.shape == (1000, 3) and np.unique(coord, axis=0).shape == (
                1000,
                3,
            )
            assert coord[:, 2].min() >= 1 and coord[:, 2].max() < len(z["ids"])
            assert (coord[:, 1] >= 0).all()
            audit.extend(z["reconstruction_cosine"])
            zero += z["zero_right"].sum(1)
            ref = z["ref_hits"]
            assert len(ref) == (1000 if model == "qwen" else 993)
            current = rank[0, : len(ref)] <= 10
            drift += (current != ref).sum()
            matched_changes += (current.any(0) != ref.any(0)).sum()
            nmatched += current.size
            hit = (rank <= 10).any(1)
            no_zero_hits.append(((rank <= 10) & (~z["zero_right"])[:, :, None]).any(1))
            groups[case["task"]].append(hit)
            overall.append(hit)
            for label, alias in enumerate(names):
                row = dict(
                    model=model,
                    index=i,
                    task=case["task"],
                    item=case["item"],
                    target=alias,
                )
                for arm, arm_name in enumerate(ARMS):
                    r = rank[arm, :, label]
                    best = r.argmin()
                    row.update(
                        {
                            arm_name + "_rank": int(r[best]),
                            arm_name + "_hits": int((r <= 10).sum()),
                            arm_name + "_best_pair": "/".join(map(str, coord[best])),
                        }
                    )
                targets.append(row)
                if (hit[:, label] != hit[0, label]).any():
                    changes.append(row)
    assert (
        len(hashes) == 1
        and len(groups) == 5
        and len(targets) == (526 if model == "qwen" else 286)
    )
    assert len(cases) == (329 if model == "qwen" else 227)
    rng = np.random.default_rng(20261212)
    tasks = sorted(groups)
    avg, draws = {}, {}
    for k in tasks:
        prompt = np.stack([h.mean(-1) for h in groups[k]])
        avg[k] = prompt.mean(0)
        draws[k] = prompt[rng.integers(len(prompt), size=(10000, len(prompt)))].mean(1)
    avg["macro"] = np.mean(list(avg.values()), axis=0)
    draws["macro"] = np.mean(list(draws.values()), axis=0)
    report = []
    for task in ["macro", *tasks]:
        group = overall if task == "macro" else groups[task]
        found = np.concatenate(group, axis=1)
        for arm, name in enumerate(ARMS):
            lo, hi = np.percentile(
                100 * (draws[task][:, arm] - draws[task][:, 0]), [2.5, 97.5]
            )
            report.append(
                dict(
                    model=model,
                    task=task,
                    method=name,
                    prompts=len(group),
                    targets=found.shape[1],
                    hits=int(found[arm].sum()),
                    recall10=round(100 * avg[task][arm], 6),
                    delta_pp=round(100 * (avg[task][arm] - avg[task][0]), 6),
                    gained=int((found[arm] & ~found[0]).sum()),
                    lost=int((found[0] & ~found[arm]).sum()),
                    delta_ci_low=round(lo, 4),
                    delta_ci_high=round(hi, 4),
                )
            )
    checks = dict(
        signature=hashes.pop(),
        min_reconstruction_cosine=float(min(audit)),
        audited_blocks=len(audit),
        reference_pair_target_decisions=int(nmatched),
        reference_pair_differences=int(drift),
        reference_any_pair_target_differences=int(matched_changes),
        zero_right_per_arm=zero.tolist(),
        targets_only_found_by_zero_right=(
            np.concatenate(overall, 1) & ~np.concatenate(no_zero_hits, 1)
        )
        .sum(1)
        .tolist(),
    )
    write(folder / "recall10.csv", report)
    write(folder / "target-ranks.csv", targets)
    if changes:
        write(folder / "changed-targets.csv", changes)
    (folder / "audit.json").write_text(json.dumps(checks, indent=2) + "\n")
    print(checks)
    for r in report[:3]:
        print(r)
    return report


if __name__ == "__main__":
    reports = []
    for model in sys.argv[1:] or ["qwen", "olmo"]:
        reports.extend(summarize(model))
    if len(reports) == 36:
        write(OUT / "recall10.csv", reports)
