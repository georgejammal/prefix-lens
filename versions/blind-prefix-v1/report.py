"""Score frozen list outputs. Labels are read here, after inference."""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from methods import ARMS, BUDGETS, METHODS
from settings import ROOT, STORAGE

BENCH = Path(__file__).resolve().parent / "benchmark"
TASKS = ("multihop", "multilingual", "typo", "association", "poetry")


def write(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    temp.replace(path)


def measure(cases, ixs, hits):
    valid = np.flatnonzero(ixs)
    by_task = defaultdict(lambda: defaultdict(list))
    for i in valid:
        task, index = cases[i][:2]
        by_task[task][index].append(hits[i])
    scores = {
        task: float(np.mean([np.mean(vals) for vals in group.values()]))
        for task, group in by_task.items()
    }
    scores["macro"] = float(np.mean(list(scores.values())))
    return scores


def audit_weights(alpha, recipes, T, arm):
    assert alpha.shape == (max(BUDGETS), T * 7)
    a = np.array([r[0] for r in recipes])[:, None]
    ix = np.arange(T * 7)[None, :]
    same, past = ix % 7 == a, ix < (T - 1) * 7
    allowed = {
        "layer": ~past & ~same,
        "time": past & same,
        "cross": past & ~same,
        "prefix": np.broadcast_to(past, same.shape),
        "joint": past | ~same,
    }[arm]
    assert (
        np.all(alpha[~allowed] == 0)
        and np.all(alpha >= 0)
        and np.allclose(alpha.sum(1), 1.0, atol=2e-6)
    )


def main(model, *, local=None, modes=None):
    cases = json.loads((BENCH / f"{model}.json").read_text())
    excluded = set(json.loads((BENCH / "vocabulary-mask.json").read_text())[model])
    with (BENCH / "target-ranks.csv").open() as f:
        ref = {
            (r["task"], r["item"], r["target"]): int(r["baseline"]) <= 10
            for r in csv.DictReader(f)
            if r["model"] == model
        }
    out = ROOT / "results" / "blind-prefix-v1" / model
    data = STORAGE / "blind-prefix-v1" / "predictions" / model
    if local is not None:
        out = data = Path(local) / model
    targets = [
        (c["task"], c["index"], c["item"], name, bool(set(c["ids"]) & set(forms)))
        for c in cases
        for name, forms in c["labels"].items()
    ]
    assert len(targets) == len(ref) == {"qwen": 526, "olmo": 286}[model]
    ref_hits = np.array([ref[t, i, n] for t, _, i, n, _ in targets])
    rows, diagnostics, all_hits, changes, audit = [], [], [], [], []
    all_modes = ("attention", "centered_attention", "rrf", "coverage")
    for method in all_modes if modes is None else modes:
        physical = "attention" if method == "centered_attention" else method
        assert physical in METHODS
        config = json.loads((out / physical / "frozen.json").read_text())
        assert config["model"] == model and len(config["recipes"]) == max(BUDGETS)
        prefix = "centered_" if method == "centered_attention" else ""
        first, ranks, base, unique = (
            defaultdict(list),
            defaultdict(list),
            [],
            defaultdict(list),
        )
        for c in cases:
            i = c["index"]
            with np.load(data / physical / f"{i:03d}.npz") as f:
                meta = json.loads(str(f["meta"]))
                assert meta["signature"] == config["signature"]
                assert all(meta[k] == c[k] for k in ("task", "item", "index", "ids"))
                assert meta["method"] == physical and meta["model"] == model
                b = f["base"]
                assert b.shape == (7, 10) and not excluded.intersection(b.ravel())
                for forms in c["labels"].values():
                    base.append(bool(np.isin(b, forms).any()))
                for arm in ARMS:
                    ids = f[prefix + arm]
                    assert ids.shape == (
                        max(BUDGETS),
                        10,
                    ) and not excluded.intersection(ids.ravel())
                    assert (np.diff(np.sort(ids, axis=1), axis=1) > 0).all()
                    audit_weights(
                        f[prefix + arm + "_weights"],
                        config["recipes"],
                        len(c["ids"]),
                        arm,
                    )
                    for budget in BUDGETS:
                        lists = ids[:budget]
                        unique[arm, budget].append(
                            (
                                len({tuple(sorted(row)) for row in lists}),
                                len(np.unique(lists)),
                            )
                        )
                    for forms in c["labels"].values():
                        match = np.isin(ids, forms)
                        found = np.argwhere(match)
                        first[arm].append(int(found[0, 0]) + 1 if len(found) else 0)
                        ranks[arm].append(int(found[0, 1]) + 1 if len(found) else 0)
        base = np.array(base)
        for j in np.flatnonzero(base != ref_hits):
            task, i, item, target, _ = targets[j]
            audit.append(
                {
                    "method": method,
                    "task": task,
                    "index": i,
                    "item": item,
                    "target": target,
                    "baseline": int(base[j]),
                    "archived": int(ref_hits[j]),
                }
            )
        for j, (task, i, item, target, seen) in enumerate(targets):
            row = {
                "model": model,
                "method": method,
                "task": task,
                "index": i,
                "item": item,
                "target": target,
                "literal_form_visible": int(seen),
                "baseline": int(base[j]),
                "archived": int(ref_hits[j]),
            }
            for arm in ARMS:
                row[arm + "_first_list"] = first[arm][j]
                row[arm + "_rank_in_first_list"] = ranks[arm][j]
            all_hits.append(row)
        for budget in BUDGETS:
            hits = {
                "vanilla": base,
                **{
                    a: (np.array(v) > 0) & (np.array(v) <= budget)
                    for a, v in first.items()
                },
            }
            for arm in ARMS:
                uniq = np.array(unique[arm, budget])
                diagnostics.append(
                    {
                        "model": model,
                        "method": method,
                        "arm": arm,
                        "budget": budget,
                        "mean_unique_lists": uniq[:, 0].mean(),
                        "mean_unique_ids": uniq[:, 1].mean(),
                    }
                )
            for selection, subset in (
                ("all", np.ones(len(targets), dtype=bool)),
                ("no_literal_match", np.array([not t[-1] for t in targets])),
            ):
                scores = {a: measure(targets, subset, h) for a, h in hits.items()}
                for task in (*TASKS, "macro"):
                    if task not in scores["vanilla"]:
                        continue
                    ix = subset & np.array([task in ("macro", t[0]) for t in targets])
                    for arm in ARMS:
                        score = scores[arm][task]
                        rows.append(
                            {
                                "model": model,
                                "method": method,
                                "budget": budget,
                                "arm": arm,
                                "subset": selection,
                                "task": task,
                                "prompts": len(
                                    {targets[j][1] for j in np.flatnonzero(ix)}
                                ),
                                "targets": int(ix.sum()),
                                "hits": int((hits[arm] & ix).sum()),
                                "recall10": 100 * score,
                                "baseline7": 100 * scores["vanilla"][task],
                                "delta_pp": 100 * (score - scores["vanilla"][task]),
                            }
                        )
                    for a, b in [("vanilla", arm) for arm in ARMS] + [
                        ("layer", "time"),
                        ("time", "cross"),
                        ("time", "prefix"),
                        ("cross", "prefix"),
                        ("prefix", "joint"),
                        ("time", "joint"),
                        ("layer", "joint"),
                        ("cross", "joint"),
                    ]:
                        changes.append(
                            {
                                "model": model,
                                "method": method,
                                "budget": budget,
                                "subset": selection,
                                "task": task,
                                "reference": a,
                                "comparison": b,
                                "delta_pp": 100 * (scores[b][task] - scores[a][task]),
                                "gained": int((ix & ~hits[a] & hits[b]).sum()),
                                "lost": int((ix & hits[a] & ~hits[b]).sum()),
                                "shared": int((ix & hits[a] & hits[b]).sum()),
                            }
                        )
        print(model, method, "completed", len(cases), flush=True)
    write(out / "scores.csv", rows)
    write(out / "contrasts.csv", changes)
    write(out / "targets.csv", all_hits)
    write(out / "diversity.csv", diagnostics)
    (out / "baseline-audit.json").write_text(json.dumps(audit, indent=2))
    print("Baseline disagreements vs archive", len(audit), flush=True)
    for row in rows:
        if (
            row["subset"] == "all"
            and row["task"] == "macro"
            and row["arm"] in ("prefix", "joint")
        ):
            print(
                row["method"],
                row["arm"],
                row["budget"],
                round(row["recall10"], 3),
                flush=True,
            )


if __name__ == "__main__":
    main(sys.argv[1])
