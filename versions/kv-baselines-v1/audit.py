"""Compare the new shared batch with both archived sweeps, prompt by prompt."""

import json
from collections import Counter
from pathlib import Path

base = Path(__file__).resolve().parents[2] / "outputs"
stats = Counter()
for f in sorted((base / "kv-baselines-v1/qwen").glob("???.json")):
    new = json.loads(f.read_bytes())
    saved = {}
    for v in ("kv-top-sites-v1", "kv-strength-v1"):
        original = json.loads((base / v / "qwen" / f.name).read_bytes())
        assert new["frozen"] == original["frozen"]
        saved.update({(r["method"], r["strength"]): r for r in original["rows"]})
    for row in new["rows"]:
        key = (row["method"], row["strength"])
        if key not in saved:
            continue
        prev = saved[key]
        stats["comparison_rows"] += 1
        stats["changed_top1"] += int(
            (row["swap_rank"] == 1) != (prev["swap_rank"] == 1)
        )
        stats["changed_rank"] += int(row["swap_rank"] != prev["swap_rank"])
        if key in [("vanilla", 2.0), ("producer_50", 8.0)]:
            stats["changed_top1_plotted"] += int(
                (row["swap_rank"] == 1) != (prev["swap_rank"] == 1)
            )
print(stats)
