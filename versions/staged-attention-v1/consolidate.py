"""Collect the main outcomes and verify the replayed direction independently."""

import csv
import json
from pathlib import Path

import numpy as np
from design import BUDGETS, CELLS

ROOT = Path(__file__).resolve().parents[2] / "outputs" / "staged-attention-v1"


def save(name, rows):
    if rows:
        with (ROOT / name).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def read(folder, file):
    with (folder / file).open() as f:
        return list(csv.DictReader(f))


def main():
    table, diagnostics, checks = [], [], []
    for model in ("qwen", "olmo"):
        folder = ROOT / model
        if not (folder / "scores.csv").is_file():
            continue
        for c in CELLS:
            proposals = []
            for i in range(1, 5):
                feedback = json.loads(
                    (folder / f"round-{i}-feedback.json").read_text()
                )[c]
                proposals.extend(feedback["all"])
                leader = feedback["best_so_far"]
                diagnostics.append(
                    dict(
                        model=model,
                        cell=c,
                        stage=i,
                        screened=len(proposals),
                        r7=100 * leader["r7"],
                        r20=100 * leader["r20"],
                        objective=100 * leader["objective"],
                        **leader["recipe"],
                    )
                )
            assert (
                len(proposals)
                == len({json.dumps(p["recipe"], sort_keys=True) for p in proposals})
                == 216
            )
        for phase in ("main", "reverse"):
            directory = folder if phase == "main" else folder / "reverse"
            if not (directory / "scores.csv").is_file():
                continue
            scores = read(directory, "scores.csv")
            audit = json.loads((directory / "baseline-audit.json").read_text())
            print(model, phase, "baseline differences", len(audit))
            if phase == "reverse":

                def get(folder, label):
                    return {
                        (r["cell"], r["task"], r["item"], r["target"]): int(r[label])
                        for r in read(folder, "first-hit.csv")
                    }

                ref = get(folder, "matched_upper")
                replay = get(directory, "original")
                assert ref.keys() == replay.keys()
                for c in CELLS:
                    for b in BUDGETS:
                        different = sum(
                            (0 < ref[k] <= b) != (0 < replay[k] <= b)
                            for k in ref
                            if k[0] == c
                        )
                        checks.append(
                            {
                                "model": model,
                                "cell": c,
                                "budget": b,
                                "disagreements": different,
                            }
                        )
                print(
                    "replay disagreements",
                    sum(r["disagreements"] for r in checks if r["model"] == model),
                )
            for c in CELLS:
                for method in sorted({s["method"] for s in scores}):
                    group = [
                        r
                        for r in scores
                        if r["cell"] == c
                        and r["subset"] == "all"
                        and r["task"] == "macro"
                        and r["method"] == method
                    ]
                    assert [int(r["budget"]) for r in group] == list(BUDGETS)
                    vals = [float(r["recall10"]) for r in group]
                    assert np.all(np.diff(vals) >= -1e-7)
                    table.append(
                        dict(
                            model=model,
                            cell=c,
                            phase=phase,
                            method=method,
                            current_at_same_depth_count=round(
                                float(group[0]["baseline_depth_count"]), 4
                            ),
                            **{
                                f"lists_{b}": round(v, 4)
                                for b, v in zip(BUDGETS, vals, strict=True)
                            },
                        )
                    )
    save("macro.csv", table)
    save("calibration-history.csv", diagnostics)
    save("replay-check.csv", checks)


if __name__ == "__main__":
    main()
