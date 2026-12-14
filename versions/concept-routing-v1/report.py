"""Recompute macro Recall@10, paired differences and diagnostics on the original held-out prompts."""

import csv, json, sys
from pathlib import Path
from collections import Counter
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "outputs"
DEST = OUT / HERE.name
TASKS = ("multihop", "multilingual", "typo", "association", "poetry")


def write(path, rows):
    with path.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def audit(name, meta):
    split = OUT / (
        "results/R0/published-model-split.csv"
        if name == "qwen"
        else "results/R1/Olmo-3-7B-Instruct/split.csv"
    )
    raw = list(csv.DictReader(split.open()))
    for key, split in [("dev", "fit"), ("test", "held-out")]:
        assert [(x["eval"], x["item"]) for x in raw if x["split"] == split] == [
            (c["task"], c["item"]) for c in meta[key]
        ]
    base = OUT / "figure1-all-v1" / name
    ref = json.loads((base / "cohort.json").read_text())
    assert set(meta["mask"]) == set(ref["mask"])
    for i, c in enumerate(meta["test"]):
        assert (
            c["ids"] == ref["ids"][i]
            and list(c["labels"]) == list(ref["targets"][i])
            and c["labels"] == ref["targets"][i]
        )
        assert all(set(ids) - set(ref["mask"]) for ids in c["labels"].values())
    return {m: np.load(base / (m + ".npz"))["ranks"] for m in ["Jpp", "Logit"]}


def add_prompt(arm, z, previous):
    """Every row is a separate algorithm, selected without the query targets."""

    def add(label, ranks):
        r = ranks.reshape(-1, ranks.shape[-1])
        assert r.min() > 0 and (len(r) <= 64 or label == "Prefix-1000")
        arm[label] = len(r), r.min(0)

    n = len(z["mapped_state"])
    spaced = np.linspace(0, n - 1, 31, dtype=int)
    anchors = np.arange(1, 8) * ((n + 1) // 8)
    for field, label, old in [
        ("mapped_state", "J++", "Jpp"),
        ("native_state", "Logit", "Logit"),
    ]:
        add(label + "-all", z[field])
        add(label + "-7", z[field][anchors])
        add(label + "-first5", z[field][:5])
        add(label + "-reference", previous[old])
    add("J++-31", z["mapped_state"][spaced])
    for label in [
        "ctx_pair",
        "fixed_pair",
        "native_pair",
        "strength",
        "impact",
        "random",
    ]:
        for count in (8, 16, 32):
            add(f"{label}-{2 * count}", z[label][:count])
    for label in ["ctx_mix", "fixed_mix", "native_mix"]:
        for count in (16, 31, 32, 63, 64):
            add(f"{label}-{count}", z[label][:count])
    for count in [16, 32]:
        add(f"ctx_attention-{count}", z["ctx_pair"][:count, 0])
        add(f"ctx_mlp-{count}", z["ctx_pair"][:count, 1])
    add("early_pair-32", z["early"])
    for label in ("ctx_plus", "fixed_plus", "ctx_pair", "random", "impact", "strength"):
        add(
            label + "-hybrid63",
            np.vstack([z["mapped_state"][spaced], z[label][:16].reshape(32, -1)]),
        )
    for label in ("ctx_mix", "fixed_mix"):
        add(label + "-hybrid63", np.vstack([z["mapped_state"][spaced], z[label][:32]]))
    return arm


def summarize(name):
    f = DEST if name == "olmo" else DEST / "qwen"
    meta = json.loads(
        (
            (OUT / "context-components-v1/olmo/manifest.json")
            if name == "olmo"
            else f / "manifest.json"
        ).read_text()
    )
    ref = audit(name, meta)
    cases = meta["test"]
    plan = json.loads((f / "plan.json").read_text())
    B = plan["blocks"]
    H = plan["heads"]
    source = set(w.casefold() for c in meta["dev"] for w in c["labels"])
    srcids = set(t for c in meta["dev"] for ids in c["labels"].values() for t in ids)
    sig = set()
    outcomes = []
    flags = []
    offset = 0
    checks = []
    selections = []
    counts = Counter()
    cells = []
    notes = []
    for i, c in enumerate(cases):
        end = offset + len(c["labels"])
        with (
            np.load(f / "eval" / f"{i:03d}.npz") as z,
            np.load(OUT / "kv-block-v1" / name / "prompts" / f"{i:03d}.npz") as p,
        ):
            for reader in (z, p):
                assert (
                    int(reader["index"]),
                    str(reader["item"]),
                    str(reader["task"]),
                    reader["targets"].tolist(),
                ) == (i, c["item"], c["task"], list(c["labels"]))
            assert p["ids"].ravel().tolist() == c["ids"] and p["names"][0] == "isolated"
            sig.add(str(z["signature"]))
            checks.append(z["min_cos"])
            arm = add_prompt({}, dict(z), {k: v[offset:end].T for k, v in ref.items()})
            for k in (16, 32, 63, 64, 1000):
                arm[f"Prefix-{k}"] = (k, p["ranks"][0, :k].min(0))
            order = z["id_ctx_pair"][:16]
            fixed = z["id_fixed_pair"][:16]
            assert (
                len(set(order)) == 16 and np.max(np.asarray(B)[z["id_early"] // H]) < 5
            )
            selections.append(len(set(order) & set(fixed)) / 16)
            counts.update(map(int, order))
            for rank, head in enumerate(order):
                j = B[head // H]
                cells.append(
                    dict(
                        model=name,
                        index=i,
                        item=c["item"],
                        task=c["task"],
                        order=rank + 1,
                        block=j,
                        head=head % H,
                        cluster=z["context"][head // H],
                        attention_best_rank=z["ctx_pair"][rank, 0].min(),
                        mlp_best_rank=z["ctx_pair"][rank, 1].min(),
                    )
                )
            fl = []
            for a, (w, ids) in enumerate(c["labels"].items()):
                clean = not bool(set(ids) & set(c["ids"]))
                novel = clean and w.casefold() not in source and not set(ids) & srcids
                fl.append([True, clean, novel])
                notes.append(
                    dict(
                        model=name,
                        index=i,
                        item=c["item"],
                        task=c["task"],
                        target=w,
                        no_prefix_id=int(clean),
                        unseen_fit_id=int(novel),
                        **{k: int(pair[1][a]) for k, pair in arm.items()},
                    )
                )
            flags.append(np.array(fl))
            outcomes.append(np.stack([a[1] <= 10 for a in arm.values()], axis=1))
        offset = end
    assert offset == len(ref["Jpp"]) and len(sig) == 1 and np.min(checks) > 0.98
    labels = list(arm)
    ix = labels.index
    allhits = np.concatenate(outcomes)
    rows = []
    diff = []
    for j, scope in enumerate(
        ["all", "absent_from_prefix", "absent_from_prefix_and_fit"]
    ):
        subset = [x[:, j] for x in flags]
        keep = np.concatenate(subset)
        scores = np.array(
            [
                a[k].mean(0) if k.any() else np.full(a.shape[1], np.nan)
                for a, k in zip(outcomes, subset)
            ]
        )
        per = {
            t: scores[
                [i for i, c in enumerate(cases) if c["task"] == t and subset[i].any()]
            ]
            for t in TASKS
        }
        means = np.stack([v.mean(0) * 100 for v in per.values()])
        val = means.mean(0)
        rng = np.random.default_rng(20261214)
        draws = np.zeros((10000, len(labels)))
        for data in per.values():
            resampled = rng.multinomial(
                len(data), np.full(len(data), 1 / len(data)), 10000
            )
            draws += (resampled @ data) * (100 / len(TASKS) / len(data))
        for k, key in enumerate(labels):
            lo, hi = np.quantile(draws[:, k], [0.025, 0.975])
            rows.append(
                dict(
                    model=name,
                    subset=scope,
                    arm=key,
                    projections=arm[key][0],
                    prompts=sum(x.any() for x in subset),
                    targets=int(keep.sum()),
                    hits=int(allhits[keep, k].sum()),
                    macro=val[k],
                    low=lo,
                    high=hi,
                    **dict(zip(TASKS, means[:, k])),
                )
            )
        for test, base in dict.fromkeys(
            [
                ("ctx_pair-32", "fixed_pair-32"),
                ("ctx_pair-32", "random-32"),
                ("ctx_pair-32", "impact-32"),
                ("ctx_pair-32", "J++-all"),
                ("ctx_mix-64", "fixed_mix-64"),
                ("fixed_mix-64", "J++-all"),
                ("fixed_mix-64", "Prefix-64"),
                ("fixed_mix-64", "fixed_pair-64"),
                ("fixed_mix-64", "native_mix-64"),
                ("native_mix-64", "J++-all"),
                ("fixed_mix-64", "Prefix-1000"),
                ("ctx_mix-64", "Prefix-1000"),
                ("ctx_mix-64", "native_mix-64"),
                ("ctx_mix-64", "ctx_pair-64"),
                ("fixed_mix-32", "Prefix-32"),
                ("ctx_mix-32", "Prefix-32"),
                ("fixed_mix-31", "J++-31"),
                (f"fixed_mix-{len(ref['Jpp'][0])}", "J++-all"),
                (f"ctx_mix-{len(ref['Jpp'][0])}", "J++-all"),
                (f"native_mix-{len(ref['Jpp'][0])}", "J++-all"),
                ("ctx_mix-64", "Prefix-64"),
                ("ctx_mix-64", "J++-all"),
                ("ctx_plus-hybrid63", "J++-all"),
                ("ctx_plus-hybrid63", "J++-31"),
                ("ctx_plus-hybrid63", "fixed_plus-hybrid63"),
                ("ctx_plus-hybrid63", "random-hybrid63"),
                ("ctx_plus-hybrid63", "Prefix-63"),
                ("ctx_mix-hybrid63", "J++-all"),
                ("ctx_mix-hybrid63", "fixed_mix-hybrid63"),
                ("ctx_mix-hybrid63", "Prefix-63"),
                ("ctx_pair-64", "Prefix-64"),
                ("early_pair-32", "J++-first5"),
            ]
        ):
            a, b = ix(test), ix(base)
            lo, hi = np.quantile(draws[:, a] - draws[:, b], [0.025, 0.975])
            diff.append(
                dict(
                    model=name,
                    subset=scope,
                    method=test,
                    reference=base,
                    difference_pp=val[a] - val[b],
                    low=lo,
                    high=hi,
                    added=int((allhits[keep, a] & ~allhits[keep, b]).sum()),
                    lost=int((~allhits[keep, a] & allhits[keep, b]).sum()),
                )
            )
    print(
        name,
        "Reconstruction minima",
        np.min(checks, 0),
        "avg overlap with fixed",
        np.mean(selections),
    )
    for k in ["J++", "Logit"]:
        print(
            k,
            "old vs new hit differences",
            np.sum(allhits[:, ix(k + "-reference")] != allhits[:, ix(k + "-all")]),
        )
    for r in rows:
        if r["subset"] == "all":
            print("%-23s %d  %5.2f" % (r["arm"], r["hits"], r["macro"]))
    write(f / "head-choices.csv", cells)
    write(
        f / "head-frequency.csv",
        [
            dict(block=B[h // H], head=h % H, prompts=n, share=n / len(cases))
            for h, n in counts.most_common()
        ],
    )
    write(f / "target-ranks.csv", notes)
    write(f / "recall.csv", rows)
    write(f / "paired.csv", diff)
    (f / "checks.json").write_text(
        json.dumps(
            dict(
                run_sig=sig.pop(),
                fit_id=plan["train_id"],
                reconstruction_min=np.min(checks, 0).tolist(),
                mean_fixed_overlap=np.mean(selections),
                unique_heads=len(counts),
                tasks=list(TASKS),
            ),
            indent=2,
        )
        + "\n"
    )
    return rows, diff


if __name__ == "__main__":
    results = [summarize(n) for n in sys.argv[1:] or ["olmo", "qwen"]]
    if len(results) == 2:
        write(DEST / "recall10.csv", results[0][0] + results[1][0])
        write(DEST / "comparisons.csv", results[0][1] + results[1][1])
