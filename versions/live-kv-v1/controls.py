"""Paired summaries for the swap controls and the suppression trajectories."""

from collections import defaultdict
import json
import numpy as np
from report import OUT, MODELS, write


def summarize_swap(kind):
    groups = defaultdict(dict)
    for i in range(90):
        item = json.loads((OUT / kind / "swap" / f"{i:03d}.json").read_text())
        for r in item["rows"]:
            k = (r["arm"], r["method"], r["first"], r["scale"], r["variant"])
            assert i not in groups[k]
            groups[k][i] = r
    results = []
    controls = []
    eligible = None
    for (arm, method, first, scale, variant), g in sorted(groups.items()):
        ids = sorted(i for i in g if g[i]["before"] == 1)
        if variant == "main":
            if eligible is None:
                eligible = ids
            assert ids == eligible
        five = [i for i in ids if g[i]["prior"] > 5]
        row = dict(
            model=kind,
            lens=arm,
            method=method,
            first_position=first,
            scale=scale,
            variant=variant,
            total=90,
            scoreable=len(g),
            eligible1=len(ids),
            hits1=sum(g[i]["rank"] == 1 for i in ids),
            eligible5=len(five),
            hits5=sum(g[i]["rank"] <= 5 for i in five),
        )
        controls.append(row)
    for arm in ("jpp", "logit"):
        for first in (0, 1):
            for method in ("vanilla", "selected", "weighted"):
                matched = [
                    r
                    for r in controls
                    if (r["lens"], r["first_position"], r["method"])
                    == (arm, first, method)
                ]
                main = [r for r in matched if r["variant"] == "main"]
                assert len(main) == 4
                winner = min(main, key=lambda r: (-r["hits1"], r["scale"]))
                scale = winner["scale"]
                result = dict(winner)
                for variant in ("answer_swap", "random_null"):
                    ctrl = groups[arm, method, first, scale, variant]
                    use = [i for i in eligible if i in ctrl]
                    result[variant + "_eligible"] = len(use)
                    result[variant + "_hits"] = sum(ctrl[i]["rank"] == 1 for i in use)
                results.append(result)
    write(kind + "-controls", controls)
    return results


def trajectory(kind):
    depth = 8 if kind == "qwen" else 4
    rows = defaultdict(list)
    for i in range(440):
        item = json.loads((OUT / kind / "suppression" / f"{i:03d}.json").read_text())
        n = len(item["response"])
        plan = np.asarray(item["plan"])
        assert not any(set(item["forms"]) & set(item["response"])) or item["overlap"]
        for record in item["rows"]:
            cond = record["condition"]
            arm = record["arm"]
            for method in ("vanilla", "kv"):
                # Minimum rank at each copied token, then across the copied response.
                use = (
                    plan[:, 2] < 0 if method == "vanilla" else np.ones(len(plan), bool)
                )
                for field in ("ranks", "ablated"):
                    if field not in record:
                        continue
                    x = np.asarray(record[field])
                    assert len(x) == 1000 and x.min() > 0
                    per_token = np.full((7, n), 10**9)
                    np.minimum.at(
                        per_token, (plan[use, 0] // depth - 1, plan[use, 1]), x[use]
                    )
                    assert (per_token < 10**9).all()
                    best = per_token.min(1)
                    rows[arm, method, cond, field].append(
                        (best, (per_token <= 10).mean(1), item["overlap"])
                    )
    summary = []
    for (arm, method, cond, field), values in sorted(rows.items()):
        if field != "ranks":
            continue
        clean = np.stack([a[0] for a in values])
        assert clean.shape == (440, 7)
        early = (clean[:, :3] <= 10).any(axis=1)
        late = (clean[:, 5:] <= 10).any(axis=1)
        pattern = early & ~late
        clamp = rows.get((arm, method, cond, "ablated"))
        info = dict(
            model=kind,
            lens=arm,
            method=method,
            condition=cond,
            n=len(values),
            literal_overlap=sum(a[2] for a in values),
            early_layers=f"{depth}/{2 * depth}/{3 * depth}",
            late_layers=f"{6 * depth}/{7 * depth}",
            early_hit10=int(early.sum()),
            late_hit10=int(late.sum()),
            early_then_absent10=int(pattern.sum()),
            early_then_absent_pct=round(100 * pattern.mean(), 3),
        )
        for j in (2, 3, 5, 6):
            info[f"hit10_L{(j + 1) * depth}_pct"] = round(
                100 * (clean[:, j] <= 10).mean(), 3
            )
            info[f"mean_token_hit10_L{(j + 1) * depth}_pct"] = round(
                100 * np.mean([a[1][j] for a in values]), 3
            )
        for key, data in (
            ("clean", clean),
            ("clamp", np.stack([a[0] for a in clamp]) if clamp else None),
        ):
            for cohort, idx in [
                ("all", np.ones(len(pattern), bool)),
                ("pattern", pattern),
            ]:
                for j in (3, 5):
                    val = (
                        np.mean(1 / data[idx, j])
                        if data is not None and np.any(idx)
                        else None
                    )
                    info[f"{cohort}_{key}_mrr_L{(j + 1) * depth}"] = (
                        round(val, 6) if val is not None else ""
                    )
        summary.append(info)
    write(kind + "-trajectories", summary)


if __name__ == "__main__":
    swaps = []
    for kind in MODELS:
        if (OUT / kind / "suppression").exists():
            trajectory(kind)
        if (OUT / kind / "swap").exists():
            swaps.extend(summarize_swap(kind))
    if swaps:
        write("swap-best", swaps)
