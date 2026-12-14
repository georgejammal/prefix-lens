"""Verify every comparison shares the same prompts and summarize upstream runs."""

import json
from collections import defaultdict
from report import OUT, write


def process(m):
    folder = OUT / m / "stock"
    cols = defaultdict(dict)
    details = []
    for i in range(90):
        d = json.loads((folder / f"{i:03d}.json").read_text())
        saved = json.loads((OUT / m / "swap" / f"{i:03d}.json").read_text())
        assert d["item"] == saved["name"]
        assert len(d["rows"]) in (0, 48)
        assert (
            len(
                {
                    (r["clean_baseline_word_rank"], r["clean_success_word_rank"])
                    for r in d["rows"]
                }
            )
            <= 1
        )
        for r in d["rows"]:
            a, method, first = r["lens"].split("-")
            first = int(first[-1])
            if first != 1:
                continue
            key = (a, method, first, float(r["scale"]))
            assert i not in cols[key]
            stride = 8 if m == "qwen" else 4
            anchors = {stride * j for j in range(1, 8)}
            pair = set(saved["selected"][a]["layers"])
            expected = {"selected": pair, "vanilla": anchors, "union": pair | anchors}
            assert set(r["layers"]) | set(r["skipped"]) == expected[method]
            prev = [
                x
                for x in saved["rows"]
                if x["arm"] == a
                and x["variant"] == "main"
                and x["method"] == method
                and x["scale"] == r["scale"]
                and x["first"] == first
            ]
            r["batched_rank"] = prev[0]["rank"] if prev else ""
            if prev:
                assert r["positions"] == prev[0]["positions"]
            cols[key][i] = r
            details.append(r)
    assert len(cols) == 24
    write(m + "-direct-prompts", details)
    grid = []
    ids = None
    for key, vals in sorted(cols.items()):
        a, method, first, s = key
        use = {i for i, r in vals.items() if r["clean_baseline_word_rank"] == 1}
        if ids is None:
            ids = use
        assert ids == use
        top5 = {i for i in use if vals[i]["clean_success_word_rank"] > 5}
        assert len(use) == (67 if m == "qwen" else 25)
        assert len(top5) == (58 if m == "qwen" else 19)
        wins = {i for i in use if vals[i]["success_word_rank"] == 1}
        baseline = {
            i for i in use if cols[a, "vanilla", first, s][i]["success_word_rank"] == 1
        }
        hits5 = sum(vals[i]["success_word_rank"] <= 5 for i in top5)
        assert all(
            vals[i]["positions"] == cols[a, "vanilla", 1, s][i]["positions"]
            for i in use
        )
        changed = (
            sum((vals[i]["batched_rank"] == 1) != (i in wins) for i in use)
            if method != "union"
            else ""
        )
        grid.append(
            dict(
                model=m,
                lens=a,
                first_position=first,
                method=method,
                scale=s,
                top1_hits=len(wins),
                top1_trials=len(use),
                top1_pct=round(100 * len(wins) / len(use), 3),
                top5_hits=hits5,
                top5_trials=len(top5),
                top5_pct=round(100 * hits5 / len(top5), 3),
                gained_vs_seven=len(wins - baseline),
                lost_vs_seven=len(baseline - wins),
                changed_from_batched_top1=changed,
            )
        )
    return grid


if __name__ == "__main__":
    grid = []
    for m in ("qwen",):
        if (OUT / m / "stock").exists():
            grid += process(m)
    if grid:
        write("qwen-direct-swap-grid", grid)
        grouped = defaultdict(list)
        for r in grid:
            grouped[r["model"], r["lens"], r["first_position"], r["method"]].append(r)
        write(
            "qwen-direct-swap-best",
            [
                min(rows, key=lambda x: (-x["top1_hits"], x["scale"]))
                for rows in grouped.values()
            ],
        )
