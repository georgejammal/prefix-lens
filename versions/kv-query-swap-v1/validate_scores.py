"""Check the exported counts against the released top-1 / top-5 evaluator."""

import pandas as pd
from lens_evals.causal_evals.probe_swap import probe_swap_success_table, best_scale_rows
from summarize import OUT

trials = pd.read_csv(OUT / "trials.csv").rename(
    columns={
        "method": "lens",
        "strength": "scale",
        "clean_original_rank": "clean_baseline_word_rank",
        "clean_swap_rank": "clean_success_word_rank",
        "edited_swap_rank": "success_word_rank",
    }
)
trials["variant"] = "main"
assert trials.groupby(["lens", "scale"])["index"].nunique().nunique() == 1
table = probe_swap_success_table(trials)
grid = pd.read_csv(OUT / "grid.csv")
assert len(table) == len(grid) == 44
for r in grid.itertuples():
    q = table[(table.lens == r.method) & (table.scale == r.strength)].iloc[0]
    assert (r.top1, r.total1, r.top5, r.total5) == (
        q.top1_hits,
        q.top1_trials,
        q.top5_hits,
        q.top5_trials,
    )
best = best_scale_rows(table)
best.to_csv(OUT / "best.csv", index=False)
print("All 44 settings agree with the J++ evaluator")
print(
    best[
        ["lens", "scale", "top1_hits", "top1_trials", "top5_hits", "top5_trials"]
    ].to_string(index=False)
)
