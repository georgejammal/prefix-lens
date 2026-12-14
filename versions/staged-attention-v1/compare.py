"""Paired held-out effects of pooling and direction at identical output budgets."""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from design import BUDGETS, CELLS

ROOT = Path(__file__).resolve().parents[2] / "outputs" / "staged-attention-v1"
PAIRS = (
    ("winner", "matched_mean"),
    ("winner", "uniform_pairs"),
    ("winner", "baseline"),
    ("winner", "seven_baseline"),
    ("ensemble", "winner"),
    ("past_tau1", "past_mean"),
    ("past_tau005", "past_mean"),
    ("matched_upper", "matched_lower"),
    ("matched_upper", "uniform_pairs"),
    ("matched_forward", "matched_upper"),
    ("matched_time", "matched_layer"),
    ("matched_cross", "matched_time"),
    ("matched_past", "matched_time"),
    ("matched_joint", "matched_past"),
)

REVERSE_PAIRS = (
    ("original", "original_anchor"),
    ("original", "original_mean"),
    ("original", "original_context"),
    ("spread_transfer", "original"),
    ("selected", "selected_anchor"),
    ("selected", "selected_mean"),
    ("selected", "selected_context"),
    ("selected", "original"),
    ("selected", "seven_baseline"),
)


def compare(model, reverse=False):
    here = ROOT / model
    if reverse:
        here = here / "reverse"
    with (here / "first-hit.csv").open() as f:
        records = list(csv.DictReader(f))
    keys = sorted({(r["task"], r["item"]) for r in records})
    tasks = sorted({t for t, _ in keys})
    assert len(keys) == {"qwen": 329, "olmo": 227}[model] and len(tasks) == 5
    policy = json.loads((here / "frozen.json").read_text())
    draws = 10000
    rng = np.random.default_rng(251211)
    weights = np.zeros((draws + 1, len(keys)))
    for t in tasks:
        ids = [i for i, k in enumerate(keys) if k[0] == t]
        p = np.full(len(ids), 1.0 / len(ids))
        weights[0, ids] = p / len(tasks)
        weights[1:, ids] = rng.multinomial(len(ids), p, draws) / (len(tasks) * len(ids))
    assert np.allclose(weights.sum(1), 1.0)
    all_scores = {}
    rows = []
    for cell in CELLS:
        by_prompt = defaultdict(list)
        for r in records:
            if r["cell"] == cell:
                by_prompt[r["task"], r["item"]].append(r)
        assert sorted(by_prompt) == keys
        names = (
            sorted(policy[cell])
            if reverse
            else sorted(policy[cell]["policies"]) + ["ensemble"]
        )
        table = []
        for key in keys:
            obs = []
            for row in by_prompt[key]:
                obs.append(
                    [int(row["baseline"])]
                    + [0 < int(row[s]) <= b for s in names for b in BUDGETS]
                )
            table.append(np.mean(obs, axis=0))
        macro = 100 * (weights @ np.array(table))
        all_scores[cell] = {"baseline": macro[:, 0]}
        for n, s in enumerate(names):
            for j, b in enumerate(BUDGETS):
                all_scores[cell][s, b] = macro[:, 1 + len(BUDGETS) * n + j]
    for cell in CELLS:
        for a, base in REVERSE_PAIRS if reverse else PAIRS:
            for b in BUDGETS:
                ref_cell = (
                    cell.split("-")[0] + "-seven" if base == "seven_baseline" else cell
                )
                ref_key = (
                    "baseline" if base in ("baseline", "seven_baseline") else (base, b)
                )
                current = all_scores[cell][a, b]
                ref = all_scores[ref_cell][ref_key]
                diff = current - ref
                low, high = np.percentile(diff[1:], [2.5, 97.5])
                rows.append(
                    {
                        "model": model,
                        "cell": cell,
                        "budget": b,
                        "method": a,
                        "reference": base,
                        "recall10": round(current[0], 4),
                        "reference_recall10": round(ref[0], 4),
                        "delta_pp": round(diff[0], 4),
                        "low_pp": round(low, 4),
                        "high_pp": round(high, 4),
                    }
                )
    with (here / "paired.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        if r["reference"] in ("matched_mean", "selected_mean"):
            print(
                r["cell"],
                r["budget"],
                r["recall10"],
                r["reference_recall10"],
                r["delta_pp"],
                r["low_pp"],
                r["high_pp"],
            )


if __name__ == "__main__":
    compare(sys.argv[1], "--reverse" in sys.argv)
