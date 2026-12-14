from pathlib import Path

import numpy as np
import pandas as pd

from analyze import SCHEMES, TASKS, bootstrap
from lens_evals.readout_evals.readout_eval_scoring import pass_at_k_over_layers

folder = Path("outputs/J++-depth-interpolation")
targets = pd.read_csv(folder / "target-ranks.csv.gz", keep_default_na=False)
targets["hit5"] = targets["best_rank_capped_11"] <= 5
methods = ["J++", "Logit", "Tuned"]
labels = [
    "Seven real layers",
    "All 63 real layers",
    "All 63 + one adjacent midpoint",
    "All 63 + two adjacent points per pair",
    "All 63 + five adjacent points per pair",
    "All 63 + one nonadjacent midpoint",
    "All 63 + two nonadjacent points per pair",
    "All 63 + five nonadjacent points per pair",
]

points = {}
draws = {}
new_counts = {}
for method in methods:
    frame = targets[targets.lens == method]
    assert len(frame) == len(SCHEMES) * 526
    per_item = (
        frame.groupby(["eval", "item", "scheme"]).hit5.mean().unstack().loc[:, SCHEMES]
    )
    assert len(per_item) == 329 and not per_item.isna().any().any()
    for task, (point, samples) in bootstrap(per_item).items():
        points[method, task] = pd.Series(100 * point, index=SCHEMES)
        draws[method, task] = pd.DataFrame(100 * samples, columns=SCHEMES)
    pair_hits = frame.pivot(
        index=["eval", "item", "intermediate"], columns="scheme", values="hit5"
    )
    for scheme, reference in [
        ("all", "seven"),
        ("adjacent-5", "all"),
        ("shuffled-5", "all"),
    ]:
        new_counts[method, scheme] = int(
            (pair_hits[scheme] & ~pair_hits[reference]).sum()
        )
    with np.load(folder / "raw" / (method + ".npz"), allow_pickle=False) as raw:
        kind, left, _, sixths = raw["points"].T
        left = left.astype(int)
        sixths = sixths.astype(int)
        for scheme in SCHEMES:
            positions = kind == "real"
            if scheme == "seven":
                positions &= np.isin(left, np.arange(8, 57, 8))
            elif "-" in scheme:
                family, count = scheme.split("-")
                grid = {"1": [3], "2": [2, 4], "5": [1, 2, 3, 4, 5]}[count]
                positions |= (kind == family) & np.isin(sixths, grid)
            data = pd.DataFrame(raw["pairs"], columns=["eval", "item", "intermediate"])
            data["rank"] = raw["ranks"][positions].min(axis=0)
            data["lens"] = method
            reference = pass_at_k_over_layers(data, [5]).set_index("eval").pass_at_k
            for task in ["macro", *TASKS]:
                assert np.isclose(
                    reference[task] * 100,
                    points[method, task][scheme],
                    atol=1e-10,
                    rtol=0,
                )


def delta(method, scheme, reference):
    sample = draws[method, "macro"]
    lo, hi = np.quantile(sample[scheme] - sample[reference], [0.025, 0.975])
    p = points[method, "macro"]
    return f"{p[scheme] - p[reference]:+.2f} [{lo:+.2f}, {hi:+.2f}]"


lines = [
    "# Recall@5 across depth on Qwen3.6-27B",
    "",
    "The saved ranks cover 329 held-out examples, five tasks, and 526 item–intermediate pairs. An intermediate is recovered when it enters the top five at any tested position. Scores average over intermediates within an item, items within a task, and then equally over tasks.",
    "",
    "| Readout positions | J++ | Logit Lens | Tuned Lens |",
    "|---|---:|---:|---:|",
]
for label, scheme in zip(labels, SCHEMES):
    lines.append(
        "| "
        + label
        + " | "
        + " | ".join(f"{points[m, 'macro'][scheme]:.2f}%" for m in methods)
        + " |"
    )
lines += [
    "",
    "## Paired differences",
    "",
    "Values are percentage points with pointwise 95% bootstrap intervals, from 20,000 paired resamples of items within each task.",
    "",
    "| Comparison | J++ | Logit Lens | Tuned Lens |",
    "|---|---:|---:|---:|",
]
for label, scheme, reference in [
    ("All real layers vs. seven", "all", "seven"),
    ("Five adjacent points vs. all real layers", "adjacent-5", "all"),
    ("Five nonadjacent points vs. all real layers", "shuffled-5", "all"),
    ("Five adjacent points vs. five nonadjacent points", "adjacent-5", "shuffled-5"),
]:
    lines.append(
        "| "
        + label
        + " | "
        + " | ".join(delta(m, scheme, reference) for m in methods)
        + " |"
    )
lines += [
    "",
    "## J++ by task",
    "",
    "| Task | Seven real | All 63 real | All real + five adjacent points |",
    "|---|---:|---:|---:|",
]
for t in TASKS:
    lines.append(
        "| "
        + t.capitalize()
        + " | "
        + " | ".join(
            f"{points['J++', t][s]:.2f}%" for s in ["seven", "all", "adjacent-5"]
        )
        + " |"
    )
lines += [
    "",
    f"Across the 526 item–intermediate pairs, J++ recovered {new_counts['J++', 'all']} additional targets by evaluating all 63 real layers. Five adjacent points per pair recovered {new_counts['J++', 'adjacent-5']} further targets. Five points per nonadjacent pair recovered {new_counts['J++', 'shuffled-5']} further targets on one fixed shuffled path.",
    "",
    "All 144 task and macro values were checked against the released scoring function using the raw rank arrays. The stored ranks preserve ranks 1 through 10 exactly.",
    "",
    "[Recall@10 and experimental setup](results.md)",
]
report = "\n".join(lines) + "\n"
(folder / "recall-at-5.md").write_text(report)
print(report)
