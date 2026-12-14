"""Validate every saved output against the frozen plan and compute paired results."""

from pathlib import Path
from collections import Counter
import numpy as np
import json, hashlib, csv

here = Path(__file__).resolve().parent
cluster = (here.parent / "results/context-components-v1").exists()
out = here.parent / "results" if cluster else here.parents[1] / "outputs"
dest = out / here.name


def bank(name):
    return out / name if cluster else out / name / "raw"


raw = bank(here.name)
fit = bank("general-pool-v1")
prior = bank("arith-route-v1")
manifest = out / "context-components-v1/olmo/manifest.json"
split = (out if cluster else out / "results") / "R1/Olmo-3-7B-Instruct/split.csv"
meta = json.loads(manifest.read_text())
tasks = ("multihop", "multilingual", "typo", "association", "poetry")
methods = ("Attention", "Attention + states", "J++")
arms = {7: np.arange(4, 29, 4), 31: np.arange(31)}
src = here.parent / "arith-route-v1"


def digest(*paths):
    return hashlib.sha256(b"".join(p.read_bytes() for p in paths)).hexdigest()


def write(name, rows):
    with (dest / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


parts = [
    here.parent / "general-pool-v1/main.py",
    manifest,
    split,
    here.parent / "live-kv-v1/reader.py",
]
sig = digest(here / "worker.py", *parts, src / "official.json", src / "contrast.json")
prev = digest(*parts)


def audit():
    dev = meta["dev"]
    count = Counter(r["task"] for r in dev)
    design = []
    mass = []
    for i, c in enumerate(dev):
        with np.load(fit / f"fit-{i:03}.npz") as z:
            assert str(z["item"]) == c["item"] and z["sig"] == prev
            design.append(z["D"])
            mass.extend(
                [1 / (5 * count[c["task"]] * len(c["labels"]))] * len(c["labels"])
            )
    assert len(dev) == 54 and len(mass) == 66
    d = np.vstack(design) * np.sqrt(np.asarray(mass) * 66)[:, None]
    rows = []
    with np.load(raw / "weights.npz") as z:
        assert (
            z["sig"] == sig
            and z["prev"] == prev
            and np.array_equal(z["anchors"], arms[7])
        )
        assert np.allclose(mass, z["mass"])
        frozen = hashlib.sha256(z["att"].tobytes() + z["both"].tobytes()).hexdigest()
        assert frozen == str(z["frozen"])
        for j in range(31):
            for i, key in enumerate(["att", "both"]):
                indices = ([j] if i else []) + list(
                    range(31 + j * 32, 31 + (j + 1) * 32)
                )
                X = d[:, indices]
                # Independent verification via the primal form of ridge.
                v = np.linalg.solve(
                    X.T @ X + np.eye(len(indices)) * np.sum(X * X) / 66,
                    X.T @ np.sqrt(66 * np.array(mass)),
                )
                assert np.allclose(v / np.linalg.norm(v), z[key][j], atol=1e-8)
                for a, w in enumerate(z[key][j]):
                    rows.append(
                        dict(
                            method=methods[i],
                            layer=j,
                            seven=j in arms[7],
                            component="state" if a < i else f"head {a - i}",
                            weight=w,
                        )
                    )
    write("coefficients", rows)
    return frozen


def load(s, i, c):
    with np.load(raw / f"{s}-{i:03}.npz") as z:
        assert (
            z["sig"] == sig
            and z["frozen"] == frozen
            and z["item"] == c.get("item", c.get("name"))
        )
        assert z["check"] > 0.98 and z["top"].shape == (3, 31, 10)
        R = z["ranks"]
        assert (
            R.shape == (3, 31, len(c["labels"]) if s == "test" else 6) and R.min() > 0
        )
        return dict(z), {
            (m, n): R[j, ls].min(0)
            for n, ls in arms.items()
            for j, m in enumerate(methods)
        }


def general():
    records = []
    prompts = {t: [] for t in tasks}
    drift = 0
    layers = []
    for i, c in enumerate(meta["test"]):
        z, r = load("test", i, c)
        assert list(z["ids"]) == c["ids"]
        with np.load(fit / f"test-{i:03}.npz") as old:
            assert list(old["ids"]) == c["ids"]
            drift += int(
                np.sum((old["ranks"][2:].min(0) <= 10) != (r["J++", 31] <= 10))
            )
        layers.append((c["task"], (z["ranks"] <= 10).mean(-1)))
        prompts[c["task"]].append([(v <= 10).mean() for v in r.values()])
        for j, label in enumerate(c["labels"]):
            records.append(
                dict(
                    task=c["task"],
                    item=c["item"],
                    target=label,
                    **{f"{m} {n}": int(v[j]) for (m, n), v in r.items()},
                )
            )
    assert len(records) == 286 and len(layers) == 227
    print("J++ 31 changes", drift)
    write("target-ranks", records)
    each = np.stack(
        [np.mean([v for group, v in layers if group == t], 0) for t in tasks]
    )
    write(
        "layers",
        [
            dict(
                method=m,
                layer=l,
                macro=each[:, i, l].mean() * 100,
                **dict(zip(tasks, each[:, i, l] * 100)),
            )
            for i, m in enumerate(methods)
            for l in range(31)
        ],
    )
    score = np.stack([np.mean(p, 0) for p in prompts.values()]) * 100
    rng = np.random.default_rng(4)
    boot = (
        np.mean(
            [
                np.array(p)[rng.integers(len(p), size=(10000, len(p)))].mean(1)
                for p in prompts.values()
            ],
            0,
        )
        * 100
    )
    summary = []
    for i, (m, n) in enumerate(r):
        base = list(r).index(("J++", n))
        delta = boot[:, i] - boot[:, base]
        lo, hi = np.percentile(delta, [2.5, 97.5])
        rec = dict(
            method=m,
            lists=n,
            macro=round(score[:, i].mean(), 4),
            **dict(zip(tasks, np.round(score[:, i], 4))),
            difference_pp=round((score[:, i] - score[:, base]).mean(), 4),
            low95=round(lo, 3),
            high95=round(hi, 3),
        )
        summary.append(rec)
        print(",".join(map(str, rec.values())))
    write("held-out", summary)


def arithmetic():
    results = []
    rows = []
    for s, n in [("official", 55), ("contrast", 80)]:
        cases = json.loads((src / f"{s}.json").read_text())
        assert len(cases) == n
        rates = {}
        old_exact = []
        new_exact = []
        greedy = []
        last_exact = []
        for i, c in enumerate(cases):
            z, r = load(s, i, c)
            with (
                np.load(prior / f"{s}-{i:03}.npz") as old,
                np.load(fit / f"{s}-{i:03}.npz") as last,
            ):
                assert np.array_equal(z["ids"], old["ids"]) and np.array_equal(
                    z["ids"], last["ids"]
                )
                old_exact.append(str(old["pred"]).strip() == c["target"].strip())
                last_exact.append(bool(last["exact"]))
            if s == "contrast":
                assert c["foil"] == cases[i ^ 1]["intermediates"][0]
            new_exact.append(bool(z["exact"]))
            greedy.append(bool(z["correct"]))
            for (m, b), v in r.items():
                rates.setdefault((m, b), []).append(v)
                rows.append(
                    dict(
                        split=s,
                        item=c["name"],
                        method=m,
                        lists=b,
                        prompt=c["prompt"],
                        answer=c["target"],
                        pred=str(z["pred"]),
                        goal=c["intermediates"][0],
                        alternative=c["foil"],
                        exact=new_exact[-1],
                        original_exact=old_exact[-1],
                        previous_exact=last_exact[-1],
                        number=v[0],
                        number_decoy=v[1],
                        operation=v[2],
                        op_decoy=v[3],
                        numeral=v[4],
                        numeral_decoy=v[5],
                    )
                )
        print(
            s,
            "exact",
            sum(new_exact),
            "changed from previous",
            sum(a != b for a, b in zip(last_exact, new_exact)),
        )
        for (m, b), v in rates.items():
            for subset, take in [
                ("all", [True] * n),
                ("exact", new_exact),
                ("original-exact", old_exact),
                ("previous-exact", last_exact),
                ("greedy", greedy),
            ]:
                for k, metric in enumerate(["number", "operation", "numeral"]):
                    y, f = np.array(v)[take, 2 * k : 2 * k + 2].T
                    win = y < f
                    pair = s == "contrast" and subset == "all"
                    rec = dict(
                        split=s,
                        subset=subset,
                        method=m,
                        lists=b,
                        label=metric,
                        n=len(y),
                        hits=sum(y <= 10),
                        recall10=round(np.mean(y <= 10) * 100, 2),
                        foil_hits=sum(f <= 10),
                        wins=sum(win),
                        ties=sum(y == f),
                        losses=sum(y > f),
                        switches=sum(win.reshape(-1, 2).all(1)) if pair else "",
                        top10_switches=sum((win & (y <= 10)).reshape(-1, 2).all(1))
                        if pair
                        else "",
                    )
                    results.append(rec)
                    if subset == "all" and metric == (
                        "number" if s == "official" else "numeral"
                    ):
                        print(",".join(map(str, rec.values())))
    write("arithmetic", results)
    write("arithmetic-ranks", rows)


if __name__ == "__main__":
    frozen = audit()
    general()
    arithmetic()
