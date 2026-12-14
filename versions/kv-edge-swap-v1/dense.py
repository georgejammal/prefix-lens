"""Separate same-strength comparisons from descriptive grid maxima."""

import csv
from pathlib import Path
from math import comb

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/kv-edge-swap-v1"
SCALES = [0.5, 1.0, 2.0, 4.0]


def compare():
    with (OUT / "trials.csv").open() as f:
        trials = list(csv.DictReader(f))
    rows = {(r["name"], r["method"], float(r["scale"] or 0)): r for r in trials}
    with (OUT / "prompts.csv").open() as f:
        prompts = list(csv.DictReader(f))
    comparisons = []
    for cutoff in (1, 5):
        ids = [r["name"] for r in prompts if r["eligible" + str(cutoff)] == "1"]

        def successes(method, k):
            return {i for i in ids if int(rows[i, method, k]["swap_rank"]) <= cutoff}

        def best(m):
            return max(SCALES, key=lambda k: len(successes(m, k)))

        for method in [
            "selected_dense",
            "current",
            "attention",
            "both",
            "random_token",
            "random_layer",
        ]:
            for label, base, alt in [("same", s, s) for s in SCALES] + [
                ("separate_maxima", best("vanilla"), best(method))
            ]:
                a, b = successes("vanilla", base), successes(method, alt)
                n = len(a ^ b)
                p = min(
                    1.0,
                    2
                    * sum(comb(n, j) for j in range(min(len(a - b), len(b - a)) + 1))
                    / (2**n),
                )
                comparisons.append(
                    dict(
                        method=method,
                        cutoff=cutoff,
                        comparison=label,
                        vanilla_strength=base,
                        method_strength=alt,
                        eligible=len(ids),
                        vanilla_wins=len(a),
                        method_wins=len(b),
                        both_win=len(a & b),
                        method_only=len(b - a),
                        vanilla_only=len(a - b),
                        neither=len(ids) - len(a | b),
                        exact_mcnemar_unadjusted=p if label == "same" else None,
                        gains="|".join(sorted(b - a)),
                        losses="|".join(sorted(a - b)),
                    )
                )
    with (OUT / "versus-vanilla.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(comparisons[0]))
        w.writeheader()
        w.writerows(comparisons)
    for r in comparisons:
        if r["method"] == "selected_dense":
            print(*list(r.values())[1:-2])
    with (OUT / "vanilla-check.csv").open() as f:
        audit = list(csv.DictReader(f))
    for k in SCALES:
        for cutoff in [1, 5]:
            summaries = []
            for phase in ["old", "new"]:
                sel = {
                    r["name"]: int(r["rank_" + phase]) <= cutoff
                    for r in audit
                    if float(r["scale"]) == k
                    and r["eligible_" + phase] == "1"
                    and (cutoff == 1 or int(r["clean_swap_" + phase]) > 5)
                }
                summaries.append(sel)
            a, b = summaries
            print(
                "vanilla",
                k,
                "top",
                cutoff,
                sum(a.values()),
                sum(b.values()),
                "eligibility change",
                sorted(a.keys() ^ b.keys()),
                "different outcome",
                [i for i in a.keys() & b.keys() if a[i] != b[i]],
            )


if __name__ == "__main__":
    compare()
