"""Exploratory label-matched frequency check using the archived rank arrays."""

import csv, json
from pathlib import Path
import numpy as np

here = Path(__file__).resolve().parent
out = here.parents[1] / "outputs" / here.name
cases = json.loads((here / "cases.json").read_text())
labels = sorted({c["target"] for c in cases})


def save(name, rows):
    with (out / name).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


result = []
freq = []
for model in ["qwen", "olmo"]:
    hits = {}
    for i, c in enumerate(cases):
        with (
            np.load(out / model / "ranks" / f"{i:03d}.npz") as r,
            np.load(out / model / "extra-ranks" / f"{i:03d}.npz") as e,
        ):
            s = r["single"]
            pair = np.vstack([r["pair"], e["pair"]])
            assert pair.shape == (70000, 2)
            arms = {
                "seven_current": s[r["anchors"], -1],
                "all_current": s[:, -1],
                "seven_prefix": s[r["anchors"]],
                "all_prefix": s,
            }
            arms.update(
                {
                    f"prefix_{b}": pair[:b]
                    for b in [1000, 2000, 3000] + list(range(10000, 70001, 10000))
                }
            )
            for name, a in arms.items():
                v = a.reshape(-1, 2)
                for j, col in enumerate(["target", "decoy"]):
                    num = int((v[:, j] <= 10).sum())
                    hits.setdefault((name, c[col], col), []).append(num / len(v))
                    freq.append(
                        dict(
                            model=model,
                            method=name,
                            index=i,
                            word=c[col],
                            role=col,
                            hits10=num,
                            lists=len(v),
                        )
                    )
    for name in arms:
        stats = []
        for w in labels:
            a = np.asarray(hits[name, w, "target"])
            b = np.asarray(hits[name, w, "decoy"])
            # Each positive prompt competes with all prompts using this exact
            # word as a decoy. Report tie-adjusted win rates separately by word.
            wins = (a[:, None] > b).mean() + 0.5 * (a[:, None] == b).mean()
            stats.append(wins)
            result.append(
                dict(
                    model=model,
                    method=name,
                    word=w,
                    positive_n=len(a),
                    negative_n=len(b),
                    target_median_per_10k=round(float(np.median(a) * 1e4), 3),
                    decoy_median_per_10k=round(float(np.median(b) * 1e4), 3),
                    win_pct=round(100 * wins, 2),
                )
            )
        result.append(
            dict(
                model=model,
                method=name,
                word="macro_mean",
                positive_n=100,
                negative_n=100,
                target_median_per_10k="",
                decoy_median_per_10k="",
                win_pct=round(100 * np.mean(stats), 2),
            )
        )
save("hit-counts.csv", freq)
save("same-word.csv", result)
