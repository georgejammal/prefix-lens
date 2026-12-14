"""Identify target-level changes from the earlier seven-layer figure."""

import csv
import gzip
import json
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parents[2]
out = root / "outputs"
folder = out / "figure1-all-v1"
old_figure = list(csv.DictReader((root / "work/prefix-note/figure1.csv").open()))
records = []
for model, archive in [("qwen", "R7/Qwen3.6-27B"), ("olmo", "R6/Olmo-3-7B-Instruct")]:
    meta = json.loads((folder / model / "cohort.json").read_text())
    keys = [
        (c["task"], c["item"], target)
        for c, labels in zip(meta["cases"], meta["targets"])
        for target in labels
    ]
    tuned = {}
    with gzip.open(out / f"results/{archive}/held-out-ranks.csv.gz", "rt") as f:
        for d in csv.DictReader(f):
            if d["lens"] == "Tuned":
                k = (d["eval"], d["item"], d["intermediate"])
                tuned[k] = min(tuned.get(k, 10**9), int(d["rank"]))
    assert set(keys) == set(tuned)
    for lens in ("Logit", "Tuned", "J", "R"):
        path = folder / model / (lens + ".npz")
        if not path.exists():
            continue
        with np.load(path) as f:
            now = f["ranks"][:, f["anchors"]].min(1)
        if lens == "Tuned":
            prev = np.array([tuned[k] for k in keys])
        else:
            if lens == "Logit":
                directory = out / f"live-kv-v1/{model}/readout"
                field = "logit_ranks"
            else:
                directory = out / f"jr-kv-v1/{model}/{lens}/prompts"
                field = "filtered_ranks" if model == "qwen" else "live_ranks"
            earlier = []
            for i, c in enumerate(meta["cases"]):
                with np.load(directory / f"{i:03d}.npz") as z:
                    assert str(z["item"]) == c["item"] and z["labels"].tolist() == list(
                        meta["targets"][i]
                    )
                    earlier.extend(z[field][:7].min(0))
            prev = np.array(earlier)
        assert len(prev) == len(now) == len(keys)
        changed = np.flatnonzero((prev <= 10) != (now <= 10))
        for i in changed:
            t, k, v = keys[i]
            records.append([model, lens, t, k, v, prev[i], now[i]])
        print(model, lens, len(changed), "changed targets")
with (folder / "seven-layer-audit.csv").open("w") as f:
    writer = csv.writer(f)
    writer.writerow(
        [
            "model",
            "lens",
            "task",
            "item",
            "target",
            "prior_best_rank",
            "matched_best_rank",
        ]
    )
    writer.writerows(records)
