"""Compare macro Recall@10 under hard per-prompt caps on projections and lists."""

import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DEST = ROOT / "outputs/qwen-sweep-v3/projection-list-budgets"
METHODS = ("uniform", "farthest-first", "vocabulary coverage")
FIELDS = [
    "projection_cap",
    "list_cap",
    "macro_recall10",
    "selector",
    "candidate_pool",
    "max_lookback",
    "mixture_size",
    "removed_family",
    "selector_projection_cap",
    "max_projections_used",
    "mean_projections_used",
    "mean_lists_returned",
    "tied_policies",
    "sweep_pool_index",
]


def make_rows():
    a = np.load(DEST / "scores.npz")
    cfg, cheap, coverage, lengths = (
        a[k] for k in ("settings", "cheap", "coverage", "pool_size")
    )
    peak = lengths.max(axis=1)
    mean = {b: np.minimum(lengths, b).mean(axis=1) for b in range(10, 251, 10)}
    rows = []
    best_each = []
    for p in range(10, 251, 10):
        for b in range(10, min(p, 100) + 1, 10):
            bi = b // 10 - 1
            # A family of deployments consists of a selector and a single
            # predeclared projection cap shared by every benchmark prompt.
            options = [(m, b, cheap[:, mi, bi]) for mi, m in enumerate(METHODS[:2])]
            options.extend(
                (METHODS[2], q, coverage[:, q // 10 - 1, bi])
                for q in range(10, p + 1, 10)
            )

            def winner(choices, p, b):
                best = max(float(score.max()) for _, _, score in choices)
                tied = []
                for m, q, score in choices:
                    for n in np.flatnonzero(np.abs(score - best) < 1e-9):
                        # Exact ties favor lower average cost then the simpler selector.
                        key = (mean[q][n], METHODS.index(m), q, n)
                        tied.append((key, m, q, n))
                _, m, q, n = min(tied, key=lambda t: t[0])
                arm, lag, k, removed = cfg[n]
                return dict(
                    zip(
                        FIELDS,
                        [
                            p,
                            b,
                            round(best, 6),
                            m,
                            arm,
                            int(lag),
                            k,
                            removed,
                            q,
                            min(q, int(peak[n])),
                            round(mean[q][n], 4),
                            round(mean[min(q, b)][n], 4),
                            len(tied),
                            int(n),
                        ],
                    )
                )

            rows.append(winner(options, p, b))
            for m in METHODS:
                best_each.append(winner([o for o in options if o[0] == m], p, b))
    return rows, best_each


def save(name, rows):
    with (DEST / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    rows, methods = make_rows()
    save("best-by-projections-and-lists.csv", rows)
    save("best-by-selector.csv", methods)
    for name, picks in [
        ("spend-and-return", [r for r in rows if r["projection_cap"] == r["list_cap"]]),
        ("by-returned-lists", [r for r in rows if r["projection_cap"] == 250]),
        (
            "by-vocab-projections",
            [r for r in rows if r["list_cap"] == min(100, r["projection_cap"])],
        ),
    ]:
        save(name + ".csv", picks)
        print(name)
        for r in picks:
            print(
                r["projection_cap"],
                r["list_cap"],
                round(r["macro_recall10"], 4),
                r["selector"],
                r["candidate_pool"],
                r["max_lookback"],
                r["mixture_size"],
                r["removed_family"],
                r["selector_projection_cap"],
            )
