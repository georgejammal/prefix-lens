"""Replay the published eligibility and success table from the raw per-prompt ranks."""

import json
from pathlib import Path
import pandas as pd
from lens_evals.causal_evals.probe_swap import probe_swap_success_table
from methods import shortlist

OUT = Path(__file__).resolve().parents[2] / "outputs" / "kv-scale-v1"
clean = {}
for stage in ["screen", "confirm", "extra"]:
    file = OUT / (stage + "-trials.csv")
    if not file.exists():
        continue
    rows = pd.read_csv(file, keep_default_na=False)
    frame = rows.rename(
        columns=dict(
            method="lens",
            original_rank_clean="clean_baseline_word_rank",
            swap_rank_clean="clean_success_word_rank",
            swap_rank="success_word_rank",
        )
    )
    frame["variant"] = "main"
    frame["scale"] = 1.0
    table = probe_swap_success_table(frame).set_index("lens")
    summary = pd.read_csv(OUT / (stage + "-scores.csv")).set_index("name")
    assert len(table) == len(summary)
    for field, ours in [
        ("top1_hits", "top1"),
        ("top1_trials", "n1"),
        ("top5_hits", "top5"),
        ("top5_trials", "n5"),
    ]:
        assert table[field].equals(summary.loc[table.index, ours])
    files = sorted((OUT / "qwen" / stage).glob("???.json"))
    print(stage, len(table), "settings agree with J++ evaluator", len(files), "items")
    data = [json.loads(p.read_bytes()) for p in files]
    scoreable = [d for d in data if d["rows"]]
    assert len(rows) == len(table) * len(scoreable)
    clean[stage] = {d["index"]: d["clean"] for d in scoreable}
    for d in scoreable:
        if stage != "screen":
            assert d["clean"] == clean["screen"][d["index"]]
    if stage == "screen":
        one = [d for d in scoreable if d["paired_clean"]["original_rank"] == 1]
        print(
            "batch/individual eligibility differences",
            [
                d["name"]
                for d in scoreable
                if (d["paired_clean"]["original_rank"] == 1)
                != (d["clean"]["original_rank"] == 1)
            ],
        )
        print(
            "batch/individual clean top-5 differences",
            [
                d["name"]
                for d in one
                if (d["paired_clean"]["swap_rank"] > 5) != (d["clean"]["swap_rank"] > 5)
            ],
        )
        selection = OUT / "qwen" / "selection.json"
        if selection.is_file():
            winners, checks = shortlist([d["rows"] for d in one])
            frozen = json.loads(selection.read_bytes())
            assert frozen["winners"] == [r.name for r in winners]
            assert list(frozen["checks"]) == [r.name for r in checks]
            print("Recomputed the same three globally selected configurations")
