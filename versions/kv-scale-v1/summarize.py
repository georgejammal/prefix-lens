"""Recompute aggregate, matched and out-of-category metrics from raw worker outputs."""

import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, median
from collections import Counter
from math import comb, isfinite
from methods import CLEAN, VANILLA, Plan, plans, shortlist

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "outputs" / "kv-scale-v1"
OLD = OUT.parent / "kv-edge-swap-v1" / "qwen"
SHA = hashlib.sha256(
    b"".join((HERE / f).read_bytes() for f in ["sweep.py", "methods.py"])
).hexdigest()


def export(file, rows):
    if not rows:
        return
    with (OUT / (file + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
        )
        w.writeheader()
        w.writerows(rows)


def load(stage):
    files = sorted((OUT / "qwen" / stage).glob("???.json"))
    if not files:
        return
    if stage == "screen":
        rows = plans()[1:]
    elif stage == "extra":
        rows = [VANILLA]
        for base in ("final", "i"):
            rows.append(Plan(base, 4.0))
            rows.extend(
                Plan(base, 4.0, "fraction", 1.0, 2.0, "all", d)
                for d in ["selected", "other_key", "random_plane", "toward"]
            )
    else:
        selection = json.loads((OUT / "qwen/selection.json").read_bytes())
        assert selection["sha256"] == SHA
        rows = [Plan(**v) for v in selection["checks"].values()]
    data = {}
    records = []
    audit = []
    for path in files:
        d = json.loads(path.read_bytes())
        orig = (OLD / path.name).read_bytes()
        prev = json.loads(orig)
        assert d["sha256"] == SHA and d["frozen"] == hashlib.sha256(orig).hexdigest()
        if stage == "extra":
            assert (
                d["extra_hash"]
                == hashlib.sha256((HERE / "extra.py").read_bytes()).hexdigest()
            )
        n = d["index"]
        s = prev["selected"]
        assert int(path.stem) == n == prev["index"] and d["name"] == prev["name"]
        assert all(d[k] == s[k] for k in ("i", "j", "p", "winner"))
        assert d["skip"] == prev["skip"]
        if d["skip"]:
            continue
        clean = d.get("paired_clean", d["clean"])
        assert set(d["rows"]) == {p.name for p in rows}
        assert d["alt"] != s["p"] and len(d["sets"]["replace"]) == 7
        assert {s["i"], s["j"]} <= set(d["sets"]["replace"])
        assert set(d["sets"]["union"]) == set(d["sets"]["seven"]) | {s["i"], s["j"]}
        d["ref"] = clean
        data[n] = d
        audit.append(
            dict(
                index=n,
                name=d["name"],
                stage=stage,
                prior_original=prev["clean"]["original_rank"],
                prior_swap=prev["clean"]["swap_rank"],
                single_original=d["clean"]["original_rank"],
                single_swap=d["clean"]["swap_rank"],
                stage_original=clean["original_rank"],
                stage_swap=clean["swap_rank"],
            )
        )
        for r in rows:
            v = d["rows"][r.name]
            diag = v["query"]
            stats = {}
            if diag:
                assert len(diag) == len(prev["tokens"])
                active = []
                for q, (target, actual, y, clipped, flag) in enumerate(diag):
                    assert all(isfinite(f) for f in (target, actual, y))
                    assert 0 <= target <= y and (flag or actual == target == 0)
                    assert (
                        bool(flag)
                        == {
                            "all": q >= d["p"],
                            "later": q > d["p"],
                            "self": q == d["p"],
                            "last": q == len(diag) - 1,
                        }[r.where]
                    )
                    if flag:
                        active.append((target, actual, y, clipped))
                stats = dict(
                    touched=len(active),
                    clipped=sum(f[3] for f in active),
                    changed=sum(f[1] > 0 for f in active),
                    median_shift_pct=100 * median(f[1] / f[2] for f in active),
                )
                if r.direction != "selected":
                    selected = d["rows"][r._replace(direction="selected").name]["query"]
                    errors = [
                        abs(a[0] - b[0]) / max(1.0, abs(b[0]))
                        for a, b in zip(diag, selected)
                    ]
                    stats["control_max_discrepancy"] = max(errors)
                    stats["control_differing_queries"] = sum(f > 1e-4 for f in errors)
                    # Batch composition can change the pre-edit residual after earlier interventions.
                    # Audit those budgets. Require identical budgets for the final serial comparisons.
                    if stage != "screen" or r.mode == "fraction":
                        assert max(errors) <= 1e-4, (n, r.name, max(errors))
            records.append(
                dict(
                    index=n,
                    name=d["name"],
                    category=d["category"],
                    i=d["i"],
                    j=d["j"],
                    key=d["p"],
                    key_token=s["earlier_token"],
                    alternative=d["alt"],
                    method=r.name,
                    **r._asdict(),
                    original_rank_clean=clean["original_rank"],
                    swap_rank_clean=clean["swap_rank"],
                    original_rank=v["original_rank"],
                    swap_rank=v["swap_rank"],
                    gap=v["gap"],
                    clean_gap=clean["gap"],
                    clean_word=clean["first_word"],
                    edited_word=v["first_word"],
                    **stats,
                )
            )
    print(stage, len(files), "prompts", len(data), "scoreable")
    export(stage + "-trials", records)
    export(stage + "-audit", audit)
    return data, rows


def eligible(data):
    one = [n for n, d in data.items() if d["ref"]["original_rank"] == 1]
    five = [n for n in one if data[n]["ref"]["swap_rank"] > 5]
    return one, five


def get(d, p):
    return d["ref"] if p == CLEAN else d["rows"][p.name]


def diff(data, ids, a, b, cut=1):
    func = lambda p: {n for n in ids if get(data[n], p)["swap_rank"] <= cut}
    first, second = func(a), func(b)
    gains, losses = first - second, second - first
    total = len(gains) + len(losses)
    prob = min(
        1,
        2
        * sum(comb(total, k) for k in range(min(len(gains), len(losses)) + 1))
        / (2**total),
    )
    return dict(
        method=a.name,
        reference=b.name,
        k=cut,
        n=len(ids),
        hits=len(first),
        baseline=len(second),
        gains=len(gains),
        losses=len(losses),
        p_unadjusted=prob,
        gained="|".join(data[n]["name"] for n in sorted(gains)),
        lost="|".join(data[n]["name"] for n in sorted(losses)),
    )


def aggregate(stage, data, rows):
    one, five = eligible(data)
    if not one:
        return
    scores = []
    pairs = []
    print(stage, "eligible", len(one), len(five))
    for p in rows:
        wins = sum(get(data[n], p)["swap_rank"] == 1 for n in one)
        top5 = sum(get(data[n], p)["swap_rank"] <= 5 for n in five)
        wrong = sum(
            get(data[n], p)["original_rank"] != 1 and get(data[n], p)["swap_rank"] != 1
            for n in one
        )
        gaps = [get(data[n], p)["gap"] - data[n]["ref"]["gap"] for n in one]
        diags = [r for n in one for r in (get(data[n], p)["query"] or []) if r[-1]]
        metrics = {}
        if diags:
            metrics = dict(
                queries=len(diags),
                pct_clipped=100 * mean(r[3] for r in diags),
                realized_nonzero=sum(r[1] > 0 for r in diags),
                median_perturbation_pct=100 * median(r[1] / r[2] for r in diags),
            )
        for b in dict.fromkeys(
            [p.baseline(), VANILLA, p._replace(direction="selected")]
        ):
            if b != p and (b in rows or b == CLEAN):
                pairs.extend([diff(data, one, p, b), diff(data, five, p, b, 5)])
        scores.append(
            dict(
                name=p.name,
                **p._asdict(),
                top1=wins,
                n1=len(one),
                pct1=100 * wins / len(one),
                top5=top5,
                n5=len(five),
                pct5=100 * top5 / len(five) if five else None,
                neither_top1=wrong,
                mean_gap_shift=mean(gaps),
                median_gap_shift=median(gaps),
                **metrics,
            )
        )
    scores.sort(key=lambda r: -r["top1"])
    export(stage + "-scores", scores)
    export(stage + "-paired", pairs)
    if stage == "screen":
        for base in ("none", "final", "i", "ij", "seven", "union"):
            group = [
                r
                for r in scores
                if r["base"] == base
                and r["direction"] == "selected"
                and r["mode"] not in ("off", "whole")
            ]
            r = group[0]
            print(r["name"], r["top1"], r["top5"])
        print("best overall", [(r["name"], r["top1"]) for r in scores[:4]])
    else:
        for r in scores:
            print(r["name"], r["top1"], r["top5"])


def categories(data):
    one, five = eligible(data)
    details = []
    for cat in sorted({data[n]["category"] for n in one}):
        train = [data[n]["rows"] for n in one if data[n]["category"] != cat]
        winners, _ = shortlist(train)
        for family, plan in zip(
            ("attention_only", "selected_residual", "seven_or_union"), winners
        ):
            for n in one:
                if data[n]["category"] != cat:
                    continue

                def hit(p):
                    return int(get(data[n], p)["swap_rank"] == 1)

                details.append(
                    dict(
                        family=family,
                        index=n,
                        name=data[n]["name"],
                        held_out=cat,
                        n_train=len(train),
                        plan=plan.name,
                        success=hit(plan),
                        residual=hit(plan.baseline()),
                        vanilla=hit(VANILLA),
                        eligible5=int(n in five),
                        success5=int(
                            n in five and get(data[n], plan)["swap_rank"] <= 5
                        ),
                    )
                )
    export("category-holdout", details)
    for family in ("attention_only", "selected_residual", "seven_or_union"):
        group = [d for d in details if d["family"] == family]
        print(
            "holdout",
            family,
            sum(d["success"] for d in group),
            "residual",
            sum(d["residual"] for d in group),
            "vanilla",
            sum(d["vanilla"] for d in group),
            "top5",
            sum(d["success5"] for d in group),
            Counter(d["plan"] for d in group).most_common(2),
        )


if __name__ == "__main__":
    for stage in ("screen", "confirm", "extra"):
        item = load(stage)
        if not item:
            continue
        data, rows = item
        aggregate(stage, data, rows)
        if stage == "screen" and len(data) == 85:
            categories(data)
