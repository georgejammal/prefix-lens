"""Treat random draws as repetitions on each prompt, never as extra prompts."""

import hashlib, json
from collections import defaultdict
import numpy as np
from report import HERE, OUT, MODELS, save
from geometry import SEED


def check(kind):
    root = OUT / kind
    rows = []
    cases = json.loads(
        (HERE.parent / "readout-ablation-v2" / f"{kind}.json").read_text()
    )
    methods = json.loads((HERE / "shortlist.json").read_text())
    sig = hashlib.sha256(
        b"".join(
            (HERE / p).read_bytes() for p in ["engine.py", "geometry.py", "repeat.py"]
        )
        + json.dumps(methods).encode()
    ).hexdigest()
    groups = defaultdict(list)
    for i, case in enumerate(cases):
        with (
            np.load(root / "repeat" / f"{i:03d}.npz") as data,
            np.load(root / "prompts" / f"{i:03d}.npz") as old,
        ):
            assert (
                data["index"] == i
                and str(data["signature"]) == sig
                and str(data["item"]) == case["item"]
            )
            assert data["task"] == old["task"] and np.array_equal(
                data["targets"], old["targets"]
            )
            assert (
                np.array_equal(data["ids"], old["ids"])
                and list(data["methods"]) == methods
            )
            assert int(data["repeats"]) == 4 and list(data["seeds"]) == [
                SEED + i + s * 1000000 for s in range(1, 5)
            ]
            assert np.all(data["sizes"] == 1000)
            found = data["best"] <= 10
            assert np.array_equal(found, data["hits"] > 0)
            assert found.shape == (4, len(methods), len(data["targets"]))
            assert float(data["min_cosine"]) > 0.975
            assert np.all(data["winner"] < data["sizes"][:, :, None])
            groups[case["task"]].append(found.mean(2) * 100)
    rng = np.random.default_rng(8303851)
    av, draws = {}, {}
    for name in sorted(groups):
        v = np.array(groups[name])
        av[name] = v.mean(0)
        w = rng.multinomial(len(v), np.ones(len(v)) / len(v), size=10000) / len(v)
        draws[name] = w @ v.mean(1)
    av["macro"] = np.mean(list(av.values()), 0)
    draws["macro"] = np.mean(list(draws.values()), 0)
    for name in ["macro", *sorted(groups)]:
        rates = av[name]
        delta = rates - rates[:, 0:1]
        diffs = draws[name] - draws[name][:, 0:1]
        bounds = np.percentile(diffs, [2.5, 97.5], axis=0)
        span = np.percentile(abs(diffs - delta.mean(0)).max(1), 95)
        for j, m in enumerate(methods):
            row = dict(
                model=kind,
                task=name,
                method=m,
                prompts=len(cases) if name == "macro" else len(groups[name]),
                recall10_mean=round(float(rates[:, j].mean()), 6),
                delta_mean=round(float(delta[:, j].mean()), 6),
                wins=int((delta[:, j] > 1e-8).sum()),
                ties=int((abs(delta[:, j]) <= 1e-8).sum()),
                delta_low=round(float(bounds[0, j]), 6),
                delta_high=round(float(bounds[1, j]), 6),
                simultaneous_low=round(float(delta[:, j].mean() - span), 6) if j else 0,
                simultaneous_high=round(float(delta[:, j].mean() + span), 6)
                if j
                else 0,
            )
            for s in range(4):
                row[f"recall10_seed_{s + 1}"] = round(float(rates[s, j]), 6)
                row[f"delta_seed_{s + 1}"] = round(float(delta[s, j]), 6)
            if name == "macro":
                print(
                    kind,
                    m,
                    round(row["recall10_mean"], 3),
                    delta[:, j].round(2),
                    bounds[:, j].round(2),
                )
            rows.append(row)
    return rows


if __name__ == "__main__":
    rows = sum([check(m) for m in MODELS], [])
    save(OUT / "repeats.csv", rows)
