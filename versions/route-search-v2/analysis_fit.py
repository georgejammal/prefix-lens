"""Check the 100-list coverage selector against all 200 scored candidates, fitting data only."""

import json, csv
from collections import defaultdict
from pathlib import Path
import numpy as np
from proposals import pilot

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/route-search-v2"
CACHE = ROOT / "work/route-fit-cache"


def labels(m):
    return json.loads(
        (ROOT / f"outputs/staged-attention-v1/previous/{m}-fit.json").read_text()
    )


def names(stage):
    if stage == "pilot":
        return list(pilot())
    return (
        ["native", "reverse", "peak", "value", "graph", "path", "write", "uniform"]
        + [
            k + s
            for k in ["native", "value", "write", "graph"]
            for s in ["_coupled", "_sample"]
        ]
        + ["previous_values", "direct_write"]
    )


def inspect(m, stage):
    rows = []
    archive = OUT / m / stage / "feedback.json"
    if not archive.exists():
        return []
    feedback = json.loads(archive.read_text())
    meta = labels(m)
    if not (CACHE / stage / m / f"{len(meta) - 1:03d}.npz").is_file():
        return []
    tests = {l: defaultdict(list) for l in feedback}
    for i, (task, item, y) in enumerate(meta):
        with np.load(CACHE / stage / m / f"{i:03d}.npz") as data:
            for l in feedback:
                ids = data[l + "ids"]
                ix = data[l + "chosen"]
                stats = []
                for forms in y.values():
                    hit = np.isin(ids, forms).any(-1)
                    chosen = np.take_along_axis(hit, ix, axis=1)
                    stats.append(
                        np.stack(
                            [
                                hit[:, :7].any(1),
                                hit[:, :24].any(1),
                                hit[:, :100].any(1),
                                chosen.any(1),
                                hit.any(1),
                            ],
                            1,
                        )
                    )
                tests[l][task].append(np.mean(stats, 0))
    for l, d in tests.items():
        macro = np.stack([np.mean(q, axis=0) for q in d.values()]).mean(0) * 100
        np.testing.assert_allclose(
            macro[:, 3], [feedback[l][k][-1] for k in names(stage)], atol=0.0001
        )
        for k, x in zip(names(stage), macro, strict=True):
            rows.append(
                dict(
                    model=m,
                    stage=stage,
                    lens=l,
                    name=k,
                    vanilla7=x[0],
                    current24=x[1],
                    first100=x[2],
                    coverage100=x[3],
                    diagnostic_all200_fit_only=x[4],
                )
            )
        best = macro[:, 3].argmax()
        print(
            m,
            stage,
            l,
            names(stage)[best],
            np.round(macro[best], 2),
            "Max candidate coverage",
            round(macro[:, 4].max(), 2),
        )
    return rows


if __name__ == "__main__":
    rows = [
        r for m in ["olmo", "qwen"] for s in ["pilot", "routing"] for r in inspect(m, s)
    ]
    with open(OUT / "fit-coverage-diagnostic.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
