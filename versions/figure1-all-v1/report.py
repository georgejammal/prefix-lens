"""Validate same-prompt readouts and bootstrap prompts within task."""

from collections import defaultdict
from pathlib import Path
import csv
import json
import hashlib
import numpy as np

here = Path(__file__).resolve().parent
root = here.parents[1]
base = root / "outputs"
out = base / here.name
arms = ("Logit", "Tuned", "J", "R", "Jpp")
names = ("Logit Lens", "Tuned Lens", "J-Lens", "R-Lens", "J++", "Prefix Lens")
tasks = ["multihop", "multilingual", "typo", "association", "poetry"]
sig = hashlib.sha256((here / "evaluate.py").read_bytes()).hexdigest()


def summarize(model):
    q = model == "qwen"
    n = 63 if q else 31
    folder = out / model
    if not (folder / "cohort.json").is_file():
        return
    info = json.loads((folder / "cohort.json").read_text())
    assert info["signature"] == sig
    anchors = info["anchors"]
    assert info["layers"] == list(range(n)) and anchors == [
        (n + 1) * k // 8 for k in range(1, 8)
    ]
    assert info["cases"] == json.loads(
        (root / f"work/readout-ablation-v2/{model}.json").read_text()
    )
    masked = set(
        json.loads((root / "work/qwen-sweep-v3/vocabulary-mask.json").read_text())[
            model
        ]
    )
    if not q:
        masked.update(
            json.loads((base / "jr-kv-v1/olmo/mask-audit.json").read_text())[
                "live_extra"
            ]
        )
    assert set(info["mask"]) == masked
    cuts = [0]
    prefix = []
    restricted = []
    items = info["cases"]
    assert len(items) == len(info["ids"]) == len(info["targets"]) == (329 if q else 227)
    for i, (c, ids, answers) in enumerate(zip(items, info["ids"], info["targets"])):
        with np.load(base / f"kv-block-v1/{model}/prompts/{i:03d}.npz") as z:
            assert (c["task"], c["item"], i) == (
                str(z["task"]),
                str(z["item"]),
                int(z["index"]),
            )
            assert (
                ids == z["ids"].ravel().tolist()
                and list(answers) == z["targets"].tolist()
            )
            assert z["names"][0] == "isolated" and z["coords"].shape == (1000, 3)
            assert all(set(forms) - masked for forms in answers.values())
            prefix.extend(z["ranks"][0].min(0) <= 10)
            # Seven full-attention blocks use a separate draw, not a subset
            # of the all-layer draw. Repeated triples share their first score.
            with np.load(base / f"prefix-seven-v1/{model}/{i:03d}.npz") as seven:
                for field in ("item", "task", "targets", "index"):
                    assert np.array_equal(seven[field], z[field])
                assert np.array_equal(seven["ids"].ravel(), z["ids"].ravel())
                assert seven["layers"].tolist() == [j - 1 for j in anchors]
                assert np.isin(seven["coords"][:, :2], seven["layers"]).all()
                assert len(seven["inverse"]) == 1000
                assert seven["ranks"].shape == (
                    min(1000, 49 * (len(ids) - 1)),
                    len(answers),
                )
                restricted.extend(seven["ranks"].min(0) <= 10)
            cuts.append(cuts[-1] + len(answers))
    assert len(prefix) == cuts[-1] == (526 if q else 286)
    matrices = []
    for arm in arms:
        if not (folder / f"{arm}.npz").is_file():
            print(model, arm, "pending")
            continue
        with np.load(folder / f"{arm}.npz") as f:
            assert str(f["signature"]) == sig and list(f["anchors"]) == anchors
            rank = f["ranks"]
            assert rank.shape == (len(prefix), n) and rank.min() >= 1
        seven = rank[:, anchors].min(1) <= 10
        full = rank.min(1) <= 10
        assert (full >= seven).all()
        print(model, arm, "seven/all hits", seven.sum(), full.sum())
        matrices.extend([seven, full])
    if len(matrices) != 10:
        return
    matrices.extend([restricted, prefix])
    data = np.stack(matrices, axis=1)
    grouped = defaultdict(list)
    for i, c in enumerate(items):
        grouped[c["task"]].append(data[cuts[i] : cuts[i + 1]].mean(0))
    means = {t: np.mean(v, 0) * 100 for t, v in grouped.items()}
    assert set(means) == set(tasks)
    means["macro"] = np.mean(list(means.values()), axis=0)
    rng = np.random.default_rng(20261212)
    draws = (
        np.mean(
            [
                np.array(v)[rng.integers(len(v), size=(10000, len(v)))].mean(1)
                for v in grouped.values()
            ],
            axis=0,
        )
        * 100
    )
    low, high = np.percentile(draws, [2.5, 97.5], axis=0)
    rows = []
    for i in range(len(matrices)):
        # Bootstrap the gain with the same resampled prompts on both sides.
        gain = lo = hi = ""
        if i % 2:
            gain = means["macro"][i] - means["macro"][i - 1]
            lo, hi = np.percentile(draws[:, i] - draws[:, i - 1], [2.5, 97.5])
            if i < 10:
                assert lo >= -1e-8
        method = names[i // 2]
        layers = 7 if i % 2 == 0 else n
        rows.append(
            dict(
                model=model,
                lens=method,
                layers=layers,
                readouts=layers if i < 10 else 1000,
                prompts=len(items),
                targets=len(prefix),
                hits=int(data[:, i].sum()),
                macro=means["macro"][i],
                lower95=low[i],
                upper95=high[i],
                gain_vs_seven_pp=gain,
                gain_lower95=lo,
                gain_upper95=hi,
                **{t: means[t][i] for t in tasks},
            )
        )
    old = {
        d["lens"]: float(d["macro_recall10"])
        for d in csv.DictReader((root / "work/prefix-note/figure1.csv").open())
        if d["model"] == model
    }
    for i, k in zip([0, 2, 4, 6, 8, 9, 11], old):
        diff = rows[i]["macro"] - old[k]
        print(model, k, "delta from prior", round(diff, 6))
        if i == 11:
            assert (
                abs(diff) < 1e-6 and abs(low[i] - (84.5572 if q else 75.2569)) < 0.0001
            )
    return rows


if __name__ == "__main__":
    both = [summarize(k) for k in ("qwen", "olmo")]
    if all(both):
        with (out / "recall10.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(both[0][0]))
            writer.writeheader()
            for part in both:
                writer.writerows(part)
        print("VERIFIED", sum(map(len, both)), "rows")
