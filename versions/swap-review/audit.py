"""Aggregate archived swap evaluations. No model calls or new interventions."""

import csv
from pathlib import Path
from collections import defaultdict
from math import comb

root = Path(__file__).resolve().parent
# Audit eligibility and denominators in the original and later swap comparisons.


def read(file):
    with (root.parent / file).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(file, rows):
    with (root / file).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


names = {x["index"]: x["name"] for x in read("kv-edge-swap-v1/prompts.csv")}
assert len(names) == 90
groups = defaultdict(dict)
refs = {}


def add(name, method, s, item, clean, prior, rank):
    if clean != "1":
        return
    k = (name, method, str(s))
    assert item not in groups[k] and int(rank) >= 1 and int(prior) >= 1, (k, item)
    groups[k][item] = (int(prior), int(rank))


def stage(model, title, file, ref="vanilla", strength="2.0"):
    label = (model, title, file)
    refs[label] = (label, ref, strength)
    return label, read(file)


for model in ("qwen", "olmo"):
    strength = "2.0" if model == "qwen" else "1.0"
    arms = ["swap-sweep", "swap-sweep-spare"] if model == "qwen" else ["swap"]
    for arm in arms:
        tag, rows = stage(
            model,
            arm,
            "swap-review/archives/" + model + "/" + arm + "/per-intervention.csv",
            "seven/dense_native",
            strength,
        )
        for x in rows:
            add(
                tag,
                x["arm"] + "/" + x["condition"],
                x.get("strength", "1.0"),
                names[x["item"]],
                x["clean_source"],
                x["clean_target"],
                x["rank"],
            )
    tag, rows = stage(
        model,
        "legacy batch",
        "live-kv-v1/" + model + "-swap-by-prompt.csv",
        "jpp/vanilla_skip0",
        strength,
    )
    for x in rows:
        for col, v in x.items():
            if col.startswith(("vanilla_", "selected_", "weighted_")):
                method, s = col.rsplit("_", 1)
                add(
                    tag,
                    x["lens"] + "/" + method,
                    s,
                    x["item"],
                    x["clean_answer"],
                    x["clean_alternative"],
                    v,
                )
    tag, rows = stage(
        model,
        "legacy direct",
        "live-kv-v1/" + model + "-direct-prompts.csv",
        "jpp-vanilla-start1",
        strength,
    )
    for x in rows:
        add(
            tag,
            x["lens"],
            x["scale"],
            x["item"],
            x["clean_baseline_word_rank"],
            x["clean_success_word_rank"],
            x["success_word_rank"],
        )
tag, rows = stage(
    "qwen", "fixed depth", "Qwen-intermediate-swap/per-prompt.csv", "seven", "1.0"
)
for x in rows:
    add(
        tag,
        x["lens"],
        x["scale"],
        x["item"],
        x["clean_baseline_word_rank"],
        x["clean_success_word_rank"],
        x["success_word_rank"],
    )
for f, fn, ref, prior, rank in [
    ("selectors", "prompts", "vanilla", "clean_swap_rank", "edited_swap_rank"),
    ("layer-types", "per-prompt", "fixed_linear", "prior", "rank"),
    ("groupmax7", "prompt-ranks", "vanilla", "prior_rank", ""),
    ("maxlogit7", "prompt-ranks", "vanilla", "prior_rank", ""),
    ("fixedkv7", "prompt-ranks", "vanilla", "clean_alternative_rank", ""),
]:
    tag, rows = stage(
        "qwen", "legacy " + f, "live-kv-v1/qwen-" + f + "/" + fn + ".csv", ref
    )
    for x in rows:
        if rank:
            add(tag, x["method"], x["scale"], x["item"], "1", x[prior], x[rank])
        else:
            for c in list(x)[5 : 10 if f == "groupmax7" else 9]:
                add(tag, c, x["strength"], x["item"], "1", x[prior], x[c])
for kind in ("edge", "query"):
    tag, rows = stage("qwen", kind, "kv-" + kind + "-swap-v1/trials.csv")
    for x in rows:
        add(
            tag,
            x["method"],
            x.get("scale", x.get("strength")),
            x["name"],
            x["clean_original_rank"],
            x["clean_swap_rank"],
            x.get("swap_rank", x.get("edited_swap_rank")),
        )
for kind in ("screen", "confirm", "extra"):
    tag, rows = stage(
        "qwen",
        kind,
        "kv-scale-v1/" + kind + "-trials.csv",
        "seven:2/off:1/2/all/selected",
    )
    for x in rows:
        add(
            tag,
            x["method"],
            x["strength"],
            x["name"],
            x["original_rank_clean"],
            x["swap_rank_clean"],
            x["swap_rank"],
        )


def outcome(data, k):
    eligible = {i for i, (p, r) in data.items() if k == 1 or p > 5}
    hits = {i for i in eligible if data[i][1] <= k}
    return eligible, hits


results = []
for (tag, method, strength), data in groups.items():
    model, run, src = tag
    ref = refs[tag]
    assert ref in groups, ref
    base = groups[ref]
    row = dict(model=model, run=run, method=method, strength=strength)
    for k in (1, 5):
        elig, hits = outcome(data, k)
        control, vanilla = outcome(base, k)
        assert elig <= control, (run, method, elig - control)
        if len(elig) != len(control):
            assert "member_" in method
        vanilla = vanilla & elig
        gained = hits - vanilla
        lost = vanilla - hits
        n = len(gained) + len(lost)
        p = min(
            1,
            2 * sum(comb(n, j) for j in range(min(len(gained), len(lost)) + 1)) / 2**n,
        )
        row.update(
            {
                f"top{k}_" + c: v
                for c, v in dict(
                    hits=len(hits),
                    eligible=len(elig),
                    pct=round(100 * len(hits) / len(elig), 3),
                    reference_hits=len(vanilla),
                    gained=len(gained),
                    lost=len(lost),
                    paired_p_unadjusted=round(p, 7),
                    gained_items="|".join(sorted(gained)),
                    lost_items="|".join(sorted(lost)),
                ).items()
            }
        )
    row.update(reference=ref[1], reference_strength=ref[2], source=src)
    results.append(row)
save("swap-audit.csv", results)
for label, ref in refs.items():
    items = [
        r
        for r in results
        if (r["model"], r["run"], r["source"]) == label
        and r["top1_eligible"] == len(groups[ref])
    ]
    best = max(items, key=lambda r: r["top1_hits"])
    print(
        *label[:2],
        len(items),
        len(groups[ref]),
        best["method"],
        best["top1_hits"],
        max(r["top5_hits"] for r in items),
    )
    if label[1] in ("screen", "confirm", "extra"):
        published = read("kv-scale-v1/" + label[1] + "-scores.csv")
        actual = {r["method"]: (r["top1_hits"], r["top5_hits"]) for r in items}
        assert actual == {
            r["name"]: (int(r["top1"]), int(r["top5"])) for r in published
        }
print("Total", len(results))
