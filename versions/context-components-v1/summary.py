"""Summarize saved OLMo ranks. This never reselects a method on test prompts."""

from review import Study, BASE, OUT, save, TASKS, CONTROL
from selection import shortlist, freeze
import numpy as np, json


def comparisons(s):
    root = BASE / "figure1-all-v1" / "olmo"
    info = json.loads((root / "cohort.json").read_text())
    manifest = json.loads((OUT / "olmo" / "manifest.json").read_text())
    assert set(info["mask"]) == set(manifest["mask"])
    prefixes = []
    for j, d in enumerate(s.cases):
        assert d["item"] == info["cases"][j]["item"] and d["ids"] == info["ids"][j]
        assert list(d["labels"].items()) == list(info["targets"][j].items())
        with np.load(BASE / "kv-block-v1" / "olmo" / "prompts" / f"{j:03d}.npz") as z:
            assert z["names"][0] == "isolated" and list(z["targets"]) == list(
                d["labels"]
            )
            assert z["ids"].ravel().tolist() == d["ids"]
            prefixes.append(z["ranks"][0])
    r = np.concatenate(prefixes, axis=1)
    assert r.shape == (1000, len(s.index))
    ret = {
        "archive_jpp": np.load(root / "Jpp.npz")["ranks"].T,
        "archive_logit": np.load(root / "Logit.npz")["ranks"].T,
    }
    for k in [16, 31, 32, 62, 64, 100, 1000]:
        ret[f"archive_pairs_{k}"] = r[:k]
    return ret


def tests(s, arms):
    mats = {
        label: np.concatenate([s.R[s.k[key]] for key in keys])
        for label, keys in arms.items()
    }
    mats.update(comparisons(s))
    best = {name: v.min(axis=0) for name, v in mats.items()}
    names = list(best)
    hits = np.stack([v <= 10 for v in best.values()], axis=1)
    prompts = (
        np.add.reduceat(hits, np.r_[0, s.counts.cumsum()[:-1]], axis=0)
        / s.counts[:, None]
    )
    rng = np.random.default_rng(20261212)
    # Resample complete prompts with replacement, separately within each task.
    replicates = np.zeros((10000, len(names)))
    for t in TASKS:
        ids = prompts[s.tasks == t]
        replicates += 20 * ids[rng.integers(len(ids), size=(10000, len(ids)))].mean(1)
    base = hits[:, names.index("control")]
    results = []
    for i, k in enumerate(names):
        r = s.description(k, best[k], len(mats[k]))
        r.pop("mrr")
        r.pop("score")
        assert (
            abs(
                r["macro"]
                - np.mean([prompts[s.tasks == t, i].mean() for t in TASKS]) * 100
            )
            < 1e-8
        )
        if k in arms:
            assert r["budget"] <= 64
        diff = hits[:, i].astype(int) - base
        lo, hi = np.percentile(
            replicates[:, i] - replicates[:, names.index("control")], [2.5, 97.5]
        )
        r.update(
            delta=100 * diff @ s.w,
            delta_lo=lo,
            delta_hi=hi,
            gained=(diff > 0).sum(),
            lost=(diff < 0).sum(),
            streams=" + ".join(arms.get(k, [])),
        )
        results.append(r)
    save("olmo-heldout.csv", results)
    targs = []
    for j, c in enumerate(s.cases):
        for label in c["labels"]:
            targs.append(
                dict(
                    item=c["item"],
                    task=c["task"],
                    label=label,
                    **{k: r[len(targs)] for k, r in best.items()},
                )
            )
    save("olmo-ranks.csv", targs)
    detail = []
    for lim in [16, 31, 32, 62, 64]:
        for label, keys in arms.items():
            layers = [
                np.linspace(0, s.n - 1, num=min(s.n, (lim + i) // len(keys)), dtype=int)
                for i in range(len(keys))
            ]
            joined = np.concatenate(
                [s.R[s.k[key], ix] for ix, key in zip(layers, keys)]
            )
            assert len(joined) <= lim
            r = s.description(label, joined.min(0), len(joined))
            r.pop("mrr")
            r.pop("score")
            detail.append(
                dict(
                    cap=lim,
                    **r,
                    indices=" + ".join(",".join(map(str, v)) for v in layers),
                )
            )
    save("olmo-budgets.csv", detail)
    for r in results:
        print(
            r["method"],
            r["budget"],
            *[round(r[t], 2) for t in ["macro", "delta", "delta_lo", "delta_hi"]],
            r["gained"],
            r["lost"],
            r["streams"],
        )
    print(
        "Control hit count differences vs figure",
        np.sum((best["control"] <= 10) != (best["archive_jpp"] <= 10)),
    )
    return results


def main():
    f = OUT / "olmo"
    assert shortlist(Study("olmo", ["dev1"])) == json.loads(
        (f / "source_choice.json").read_text()
    )
    d = Study("olmo", ["dev1", "dev2"])
    d.summarize()
    arms = json.loads((f / "frozen.json").read_text())["arms"]
    assert freeze(d) == arms
    study = Study("olmo", ["confirm"])
    assert len(study.cases) == 227 and len(study.index) == 286
    tests(study, arms)
    indiv = []
    for name in study.names:
        row = study.description(name, study.R[study.k[name]].min(0), 31)
        row.pop("mrr")
        row.pop("score")
        indiv.append(row)
    save("olmo-individual.csv", indiv)


if __name__ == "__main__":
    main()
