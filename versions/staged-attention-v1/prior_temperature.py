"""Re-score the prior fixed seven-query fit predictions for each temperature."""

import csv
import json
from pathlib import Path

import numpy as np
from design import fit_weights

OUT = Path(__file__).resolve().parents[2] / "outputs"
ROOT = OUT / "staged-attention-v1"
for model in ("qwen", "olmo"):
    old = json.loads(
        (OUT / "blind-prefix-v1" / model / "coverage" / "frozen.json").read_text()
    )
    bank = old["candidate_bank"]
    labels = {
        (t, i): y
        for t, i, y in json.loads((ROOT / "previous" / f"{model}-fit.json").read_text())
    }
    assert sorted(labels) == sorted(map(tuple, old["fit_keys"]))
    hits = []
    meta = []
    for i in range(len(labels)):
        with np.load(ROOT / "previous" / model / f"{i:03d}.npz") as f:
            key = tuple(json.loads(str(f["key"])))
            ids = f["ids"]
        gold = labels.pop(key)
        for forms in gold.values():
            hits.append(np.isin(ids, forms).any(1))
            meta.append((*key, len(gold)))
    w = fit_weights(meta)
    matrix = np.array(hits)
    covered = np.zeros(len(w), bool)
    for step in old["fit_order"]:
        covered |= matrix[:, step["index"]]
        assert np.isclose(w @ covered, step["fit_recall"])
    rows = []
    for i in range(0, len(bank), 7):
        cfg = bank[i : i + 7]
        assert len({tuple(x[1:]) for x in cfg}) == 1 and len({x[0] for x in cfg}) == 7
        _, tau, weight, centered = bank[i]
        rows.append(
            {
                "model": model,
                "tau": tau,
                "weight": weight,
                "centered": centered,
                "fit_r7": 100 * float(w @ matrix[:, i : i + 7].any(1)),
            }
        )
    with (ROOT / f"prior-{model}-seven.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for r in sorted(rows, key=lambda x: x["tau"]):
        if not r["centered"] and r["weight"] == 1.0:
            print(r)
    print("Best fit only", max(rows, key=lambda r: r["fit_r7"]))
