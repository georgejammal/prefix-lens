"""Does the attention intervention add anything to editing the same current state?"""

import csv
from pathlib import Path
from statistics import mean, median

OUT = Path(__file__).resolve().parents[2] / "outputs/kv-edge-swap-v1"


def main():
    with (OUT / "prompts.csv").open() as f:
        items = {int(d["index"]): d for d in csv.DictReader(f) if d["eligible1"] == "1"}
    with (OUT / "trials.csv").open() as f:
        rows = {
            (int(r["index"]), r["method"], float(r["scale"] or 0)): r
            for r in csv.DictReader(f)
            if r["eligible1"] == "1"
        }
    if not items:
        return
    comparisons = []
    for k in (0.5, 1.0, 2.0, 4.0):
        for main, ref in [
            ("both", "current"),
            ("attention", "clean"),
            ("both", "random_token"),
            ("both", "random_layer"),
            ("remove", "clean"),
        ]:
            if main == "remove" and k != 0.5:
                continue
            strength = k if main != "remove" else 0.0
            diffs = []
            for i, d in items.items():
                before = (
                    rows[i, ref, k]
                    if ref != "clean"
                    else {
                        name[6:]: v
                        for name, v in d.items()
                        if name.startswith("clean_")
                    }
                )
                after = rows[i, main, strength]
                diffs.append(
                    dict(
                        method=main,
                        reference=ref,
                        scale=strength or None,
                        old_rank=int(before["swap_rank"]),
                        new_rank=int(after["swap_rank"]),
                        changed_word=before["first_word"] != after["first_word"],
                        gap_change=float(after["gap"]) - float(before["gap"]),
                        edge_relative=float(after["edge_effective_norm"])
                        / float(after["edge_output_norm"]),
                    )
                )
            steps = [r["gap_change"] for r in diffs]
            comps = dict(
                method=main,
                reference=ref,
                scale=strength or None,
                n=len(diffs),
                top1_gains=sum(c["new_rank"] == 1 < c["old_rank"] for c in diffs),
                top1_losses=sum(c["old_rank"] == 1 < c["new_rank"] for c in diffs),
                swap_rank_improved=sum(c["new_rank"] < c["old_rank"] for c in diffs),
                swap_rank_worsened=sum(c["new_rank"] > c["old_rank"] for c in diffs),
                any_top_word_change=sum(r["changed_word"] for r in diffs),
                gap_increase=sum(x > 0 for x in steps),
                gap_decrease=sum(x < 0 for x in steps),
                mean_change=mean(steps),
                median_change=median(steps),
                median_abs_change=median(map(abs, steps)),
                median_delta_over_attention_pct=100
                * median(r["edge_relative"] for r in diffs),
            )
            comparisons.append(comps)
            if k == 2 or main == "remove":
                print(comps)
    with (OUT / "effects.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(comparisons[0]))
        w.writeheader()
        w.writerows(comparisons)


if __name__ == "__main__":
    main()
