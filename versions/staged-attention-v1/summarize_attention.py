"""Score only after the held-out prediction files are fixed."""

import csv
import json
from collections import defaultdict

import numpy as np
from design import BUDGETS, CELLS


def write(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def score(model, source, out, bench, sig):
    cases = json.loads((bench / f"{model}.json").read_text())
    excluded = set(json.loads((bench / "vocabulary-mask.json").read_text())[model])
    with (bench / "target-ranks.csv").open() as f:
        ref = {
            (r["task"], r["item"], r["target"]): int(r["baseline"]) <= 10
            for r in csv.DictReader(f)
            if r["model"] == model
        }
    tasks = sorted({r["task"] for r in cases})
    assert len(tasks) == 5
    rows, details, diag, audit = [], [], [], []
    data = defaultdict(list)
    for c in cases:
        with np.load(source / f"{c['index']:03d}.npz") as f:
            assert (
                str(f["signature"]) == sig
                and str(f["task"]) == c["task"]
                and str(f["item"]) == c["item"]
            )
            assert f["tokens"].tolist() == c["ids"]
            for cell in CELLS:
                names = f[cell + "_names"].tolist()
                base = f[cell + "_baseline"]
                ids = f[cell + "_ids"]
                summary = f[cell + "_summary"]
                assert ids.shape == (len(names), max(BUDGETS), 10)
                assert not excluded.intersection(
                    ids.ravel()
                ) and not excluded.intersection(base.ravel())
                assert (np.diff(np.sort(ids, axis=2), axis=2) > 0).all()
                assert np.allclose(summary[:, :, 1:4].sum(2), 1.0, atol=2e-4)
                for j, name in enumerate(names):
                    for b in BUDGETS:
                        sub = ids[j, :b]
                        s = summary[j, :b].mean(0)
                        diag.append(
                            {
                                "model": model,
                                "cell": cell,
                                "task": c["task"],
                                "item": c["item"],
                                "method": name,
                                "budget": b,
                                "distinct_lists": len({tuple(sorted(r)) for r in sub}),
                                "distinct_tokens": len(np.unique(sub)),
                                "context_share": s[0],
                                "layer_only_mass": s[1],
                                "time_only_mass": s[2],
                                "cross_mass": s[3],
                                "earlier_mass": s[4],
                                "mean_lag": s[5],
                                "entropy": s[6],
                                "largest_mass": s[7],
                            }
                        )
                for target, forms in c["labels"].items():
                    key = c["task"], c["item"], target
                    literal = bool(set(c["ids"]) & set(forms))
                    control = bool(np.isin(base, forms).any())
                    if cell == "jpp-seven" and control != ref[key]:
                        audit.append([*key, control, ref[key]])
                    match = np.isin(ids, forms).any(-1)
                    first = np.where(match.any(-1), 1 + match.argmax(-1), 0)
                    details.append(
                        dict(
                            model=model,
                            cell=cell,
                            task=c["task"],
                            item=c["item"],
                            target=target,
                            literal=int(literal),
                            baseline=int(control),
                            **dict(zip(names, first, strict=True)),
                        )
                    )
                    for j, name in enumerate(names):
                        data[cell, name].append(
                            (c["task"], c["index"], literal, control, int(first[j]))
                        )
    assert len(details) == len(ref) * len(CELLS)
    for (cell, name), examples in data.items():
        for subset in ("all", "no_literal_match"):
            grouped = defaultdict(list)
            for task, i, literal, baseline, first in examples:
                if subset == "no_literal_match" and literal:
                    continue
                grouped[task, i].append([baseline] + [0 < first <= b for b in BUDGETS])
            table = np.array([np.mean(v, axis=0) for v in grouped.values()])
            t = np.array([k[0] for k in grouped])
            task_scores = {
                task: table[t == task].mean(0) for task in tasks if (t == task).any()
            }
            task_scores["macro"] = np.stack(list(task_scores.values())).mean(0)
            for task, values in task_scores.items():
                entries = [
                    v
                    for (tt, _), group in grouped.items()
                    if tt == task or task == "macro"
                    for v in group
                ]
                mat = np.asarray(entries)
                for j, b in enumerate(BUDGETS, 1):
                    rows.append(
                        {
                            "model": model,
                            "cell": cell,
                            "method": name,
                            "subset": subset,
                            "task": task,
                            "budget": b,
                            "recall10": 100 * values[j],
                            "baseline_depth_count": 100 * values[0],
                            "delta_pp": 100 * (values[j] - values[0]),
                            "targets": len(entries),
                            "gained": int((mat[:, j] & ~mat[:, 0]).sum()),
                            "lost": int((~mat[:, j] & mat[:, 0]).sum()),
                        }
                    )
    write(out / "scores.csv", rows)
    write(out / "first-hit.csv", details)
    write(out / "diagnostics.csv", diag)
    (out / "baseline-audit.json").write_text(json.dumps(audit, indent=1))
    print("Seven-layer J++ target disagreements", len(audit), flush=True)
    for r in rows:
        if (
            r["method"] in ("winner", "ensemble")
            and r["subset"] == "all"
            and r["task"] == "macro"
        ):
            print(
                r["cell"], r["method"], r["budget"], round(r["recall10"], 3), flush=True
            )
