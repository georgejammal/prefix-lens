"""Verify frozen coefficients and calculate matched held-out and arithmetic results."""

from pathlib import Path
import csv, hashlib, json
import numpy as np

here = Path(__file__).resolve().parent
out = here.parents[1] / "outputs"
dest = out / here.name
raw = dest / "raw"
prior = out / "arith-route-v1/raw"
split = out / "results/R1/Olmo-3-7B-Instruct/split.csv"
if (here.parent / "results" / "context-components-v1").exists():
    out = here.parent / "results"
    dest = raw = out / here.name
    prior = out / "arith-route-v1"
    split = out / "R1/Olmo-3-7B-Instruct/split.csv"

manifest = out / "context-components-v1/olmo/manifest.json"
meta = json.loads(manifest.read_text())
tasks = ("multihop", "multilingual", "typo", "association", "poetry")


def write(name, rows):
    with (dest / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def digest(*paths):
    return hashlib.sha256(b"".join(p.read_bytes() for p in paths)).hexdigest()


sig = digest(
    here / "main.py",
    manifest,
    split,
    here.parent / "live-kv-v1/reader.py",
)


def baseline():
    # Exact same single layer for all test prompts. Only inspect calibration ranks.
    subset = {t: [] for t in tasks}
    for i, c in enumerate(meta["dev"]):
        with np.load(out / f"concept-routing-v1/fit/{i:03}.npz") as d:
            assert str(d["item"]) == c["item"] and list(d["targets"]) == list(
                c["labels"]
            )
            subset[c["task"]].append((d["mapped_state"] <= 10).mean(1))
    values = np.mean([np.mean(g, axis=0) for g in subset.values()], axis=0)
    print("One-list baseline, 0-based layer", int(values.argmax()), values.max())
    return int(values.argmax())


layer = baseline()


def audit():
    fit = []
    for i, c in enumerate(meta["dev"]):
        with np.load(raw / f"fit-{i:03}.npz") as d:
            assert (
                str(d["sig"]) == sig
                and str(d["item"]) == c["item"]
                and d["check"] > 0.98
            )
            fit.append(d["D"])
    data = np.vstack(fit).astype(float)
    assert data.shape == (66, 1023)
    rows = []
    with np.load(raw / "weights.npz") as w:
        assert sig == str(w["sig"]) and np.isclose(sum(w["mass"]), 1)
        a = np.sqrt(w["mass"] * len(data))
        for name, offset in [("att", 31), ("both", 0)]:
            X = data[:, offset:] * a[:, None]
            gram = X @ X.T
            calc = X.T @ np.linalg.solve(
                gram + np.eye(len(X)) * np.mean(gram.diagonal()), a
            )
            assert np.allclose(calc / np.linalg.norm(calc), w[name], atol=1e-8)
            for j in np.argsort(-abs(w[name])):
                k = j + offset
                rows.append(
                    dict(
                        method=name,
                        layer=k if k < 31 else (k - 31) // 32,
                        head="" if k < 31 else (k - 31) % 32,
                        coefficient=w[name][j],
                    )
                )
        frozen = hashlib.sha256(w["att"].tobytes() + w["both"].tobytes()).hexdigest()
    write("coefficients", rows)
    return frozen


def load(split, i, c):
    with np.load(raw / f"{split}-{i:03}.npz") as z:
        assert str(z["sig"]) == sig and str(z["frozen"]) == frozen
        assert str(z["item"]) == c.get("item", c.get("name"))
        assert z["check"] > 0.98 and z["top"].shape == (33, 10)
        d = dict(z)
    R = d["ranks"]
    assert R.shape == (33, len(c["labels"]) if split == "test" else 6) and R.min() > 0
    return d, {
        "J++ 7": R[2 + np.arange(4, 29, 4)].min(0),
        "J++ 31": R[2:].min(0),
        "J++ one": R[layer + 2],
        "Attention": R[0],
        "Attention + states": R[1],
    }


def evaluate():
    results = []
    bytask = {}
    changes = 0
    for i, c in enumerate(meta["test"]):
        d, r = load("test", i, c)
        assert list(d["ids"]) == c["ids"]
        with np.load(out / f"concept-routing-v1/eval/{i:03}.npz") as z:
            assert str(z["item"]) == c["item"] and list(z["targets"]) == list(
                c["labels"]
            )
            changes += int(
                np.sum((r["J++ 31"] <= 10) != (z["mapped_state"].min(0) <= 10))
            )
        for method, arr in r.items():
            bytask.setdefault(method, {t: [] for t in tasks})[c["task"]].append(
                (arr <= 10).mean()
            )
        for j, y in enumerate(c["labels"]):
            results.append(
                dict(
                    task=c["task"],
                    item=c["item"],
                    target=y,
                    **{m: int(v[j]) for m, v in r.items()},
                )
            )
    write("target-ranks", results)
    summary = []
    for m, b in bytask.items():
        scores = {t: np.mean(vals) * 100 for t, vals in b.items()}
        record = dict(
            method=m,
            projections={"J++ 7": 7, "J++ 31": 31}.get(m, 1),
            macro=round(np.mean(list(scores.values())), 3),
            **{t: round(s, 3) for t, s in scores.items()},
        )
        print(record)
        summary.append(record)
    write("held-out", summary)
    print("J++ 31 top10 flags changed from previous:", changes)


def arithmetic():
    result = []
    rows = []
    for s in ["official", "contrast"]:
        cases = json.loads((here.parent / "arith-route-v1" / f"{s}.json").read_text())
        old_correct = []
        exact = []
        correct = []
        changes = 0
        by = {}
        for i, c in enumerate(cases):
            d, r = load(s, i, c)
            with np.load(prior / f"{s}-{i:03}.npz") as old:
                assert np.array_equal(d["ids"], old["ids"]) and old["item"] == d["item"]
                old_correct.append(str(old["pred"]).strip() == c["target"].strip())
                changes += int(str(old["pred"]) != str(d["pred"]))
            exact.append(bool(d["exact"]))
            correct.append(bool(d["correct"]))
            for m, a in r.items():
                by.setdefault(m, []).append(a)
                rows.append(
                    dict(
                        split=s,
                        method=m,
                        item=c["name"],
                        prompt=c["prompt"],
                        goal=c["intermediates"][0],
                        alternative=c["foil"],
                        answer=c["target"],
                        pred=str(d["pred"]),
                        exact=exact[-1],
                        old_exact=old_correct[-1],
                        number=a[0],
                        alternative_rank=a[1],
                        op=a[2],
                        op_decoy=a[3],
                        numeral=a[4],
                        numeral_decoy=a[5],
                    )
                )
        print(
            s,
            "pred changes",
            changes,
            "exact",
            sum(exact),
            "previous subset changes",
            sum(a != b for a, b in zip(exact, old_correct)),
        )
        for m, x in by.items():
            for group, take in [
                ("all", [True] * len(x)),
                ("exact", exact),
                ("prior-exact", old_correct),
                ("greedy", correct),
            ]:
                for k, label in enumerate(["number", "operation", "numeral"]):
                    y, f = np.array(x)[take, 2 * k : 2 * k + 2].T
                    win = y < f
                    paired = s == "contrast" and group == "all"
                    rec = dict(
                        split=s,
                        subset=group,
                        method=m,
                        label=label,
                        n=len(y),
                        hits=sum(y <= 10),
                        recall10=round(np.mean(y <= 10) * 100, 2),
                        foil_hits=sum(f <= 10),
                        wins=sum(win),
                        ties=sum(y == f),
                        losses=sum(y > f),
                        switches=sum(win.reshape(-1, 2).all(1)) if paired else "",
                        top10_switches=sum((win & (y <= 10)).reshape(-1, 2).all(1))
                        if paired
                        else "",
                    )
                    result.append(rec)
                    if group in ["all", "exact"] and label == (
                        "number" if s == "official" else "numeral"
                    ):
                        print(
                            s,
                            group,
                            m,
                            *[
                                rec[k]
                                for k in [
                                    "n",
                                    "hits",
                                    "foil_hits",
                                    "wins",
                                    "switches",
                                    "top10_switches",
                                ]
                            ],
                        )
    write("arithmetic", result)
    write("arithmetic-ranks", rows)


if __name__ == "__main__":
    frozen = audit()
    evaluate()
    arithmetic()
