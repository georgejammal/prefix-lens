"""Verify the compact kit offline. Run 'python replay_scores.py' in the extracted directory."""

from pathlib import Path
import csv, json
import numpy as np

ROOT = Path(__file__).resolve().parent


def replay(model):
    folder = ROOT / model
    cases = json.loads((folder / "benchmark.json").read_text())
    blocked = set(json.loads((ROOT / "vocabulary-mask.json").read_text())[model])
    data = np.load(folder / "selected-predictions.npz")
    names = data["names"].tolist()
    pred = data["pred"]
    lengths = data["length"]
    costs = data["costs"]
    assert pred.shape == (len(cases), len(names), 100, 10)
    assert lengths.max() <= 100 and costs.max() <= 200
    assert np.all(pred[np.arange(100)[None, None, :] >= lengths[:, :, None]] == -1)
    assert not np.isin(pred, list(blocked)).any()
    tasks = np.array([c["task"] for c in cases])
    groups = sorted(set(tasks))
    ref = {
        (r["method"], r["task"], int(r["list_cap"])): r
        for r in csv.DictReader(open(ROOT / "selected-results.csv"))
        if r["model"] == model
    }
    assert set(k for k, t, b in ref) == set(names)
    verified = 0
    for cut in [7, 20, 50, 100]:
        estimates = []
        pooled = []
        for i, r in enumerate(cases):
            forms = r["labels"].values()
            top = pred[i, :, :cut, :]
            hits = np.asarray(
                [
                    [np.isin(top[:, :, :k], v).any(axis=(1, 2)) for k in [1, 5, 10]]
                    for v in forms
                ]
            )
            estimates.append(hits.mean(0))
            pooled.append(hits[:, 2].sum(0))
        estimates = np.array(estimates)
        pooled = np.array(pooled)
        averages = np.stack([estimates[tasks == t].mean(0) for t in groups])
        for tag in groups + ["macro"]:
            mean = averages.mean(0) if tag == "macro" else averages[groups.index(tag)]
            hits = pooled.sum(0) if tag == "macro" else pooled[tasks == tag].sum(0)
            for j, name in enumerate(names):
                row = ref[name, tag, cut]
                goals = np.asarray(
                    [float(row[k]) for k in ["recall1", "recall5", "recall10"]]
                )
                np.testing.assert_allclose(
                    mean[:, j] * 100, goals, atol=0.00001, rtol=0
                )
                assert int(hits[j]) == int(row["hits10"])
                verified += 1
    print(
        model, len(cases), "prompts,", len(names), "methods,", verified, "verified rows"
    )
    return verified


if __name__ == "__main__":
    checked = sum(replay(m) for m in ["qwen", "olmo"])
    print("All", checked, "rows agree for Recall@1, @5 and @10.")
