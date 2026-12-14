"""Grade the original frozen route banks returning all 200 raw top-ten lists."""

from pathlib import Path
from collections import defaultdict
import csv, json, numpy as np

ROOT = Path(__file__).resolve().parents[2]
out = ROOT / "outputs/qwen-readout200-v1"
cases = json.loads((ROOT / "work/blind-prefix-v1/benchmark/qwen.json").read_text())
results = defaultdict(list)
for i, c in enumerate(cases):
    with np.load(ROOT / "outputs/route-search-v2/qwen/core/test" / f"{i:03d}.npz") as f:
        assert int(f["index"]) == i and f["tokens"].tolist() == c["ids"]
        for key in f:
            if not key.endswith("__raw") or not key.startswith(("logit__", "jpp__")):
                continue
            x = f[key]
            if len(x) != 200:
                continue
            assert x.shape == (200, 10)
            d = np.stack([np.isin(x, v).any(1) for v in c["labels"].values()], 1)
            results[key].append(np.stack([d[:100].any(0), d.any(0)]))
tasks = np.array([c["task"] for c in cases])
rows = []
for key, hits in results.items():
    scores = np.stack([h.mean(1) for h in hits])
    by = {t: scores[tasks == t].mean(0) for t in sorted(set(tasks))}
    for t, s in [("macro", np.mean(list(by.values()), 0)), *by.items()]:
        rows.append(
            dict(
                archived_method=key,
                task=t,
                projections=200,
                returned_lists=200,
                first100=round(100 * s[0], 6),
                all200=round(100 * s[1], 6),
            )
        )
with (out / "archived-route-recall10.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(
    "Best archived strict rows:",
    sorted(
        [(r["all200"], r["archived_method"]) for r in rows if r["task"] == "macro"],
        reverse=True,
    )[:5],
)
