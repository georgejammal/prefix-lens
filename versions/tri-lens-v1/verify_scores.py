"""Check every summary cutoff independently using raw saved ranks."""

import csv, json
from pathlib import Path
from collections import defaultdict
from statistics import mean
import numpy as np

root = Path(__file__).resolve().parents[2] / "outputs/tri-lens-v1"
for model, anchors in [
    ("olmo", [4, 8, 12, 16, 20, 24, 28]),
    ("qwen", [8, 16, 24, 32, 40, 48, 56]),
]:
    p = root / model
    meta = json.loads((p / "manifest.json").read_text())
    methods = json.loads((p / "fit.json").read_text())["projections"]
    assert all(n <= 100 for n in methods.values())
    tables = list(csv.DictReader((p / "general.csv").open()))
    controls = list(csv.DictReader((p / "controls.csv").open()))
    scores = defaultdict(lambda: defaultdict(list))
    winners = defaultdict(list)
    for split in ["test", "official", "contrast", "same_test"]:
        for i, c in enumerate(meta["sets"][split]):
            with np.load(p / "eval" / f"{split}-{i:03}.npz") as d:
                for k, num in methods.items():
                    allr = d[k]
                    assert len(allr) == num
                    for n in sorted({7, 31, methods["jpp"], num}):
                        if k == "jpp" and n not in (7, num):
                            continue
                        mat = allr[anchors] if k == "jpp" and n == 7 else allr[:n]
                        best = {
                            label: min(map(int, col))
                            for label, col in zip(
                                d["targets"].tolist(), mat.T, strict=True
                            )
                        }
                        if split == "test":
                            scores[k, n][c["task"]].append(
                                mean(int(r <= 10) for r in best.values())
                            )
                        else:
                            for kind, x, y in [
                                ("aliases", "accepted", "alt"),
                                (
                                    "literal" if split == "official" else "matched",
                                    "y",
                                    "foil",
                                ),
                            ]:
                                if x not in best or y not in best:
                                    continue
                                wins = best[x] <= min(10, best[y])
                                winners[f"{k}-{n}", split, c["task"], kind].append(
                                    (wins, best[x] == best[y])
                                )
    for rec in tables:
        k = rec["reader"]
        if k not in methods or rec["subset"] != "full":
            continue
        obs = 100 * mean(mean(u) for u in scores[k, int(rec["projections"])].values())
        assert abs(float(rec["macro"]) - obs) < 1e-8
    for r in controls:
        vals = winners[r["arm"], r["split"], r["task"], r["kind"]]
        assert len(vals) == int(r["both_scorable"])
        assert sum(w for w, t in vals) == int(r["win10"])
        assert sum(w and t for w, t in vals) == int(r["tie10"])
        if r["pairs"]:
            assert sum(
                a[0] and b[0] for a, b in zip(vals[::2], vals[1::2], strict=True)
            ) == int(r["switched_in10"])
    print(
        model, "verified", len(scores), "macro scores and", len(controls), "comparisons"
    )
