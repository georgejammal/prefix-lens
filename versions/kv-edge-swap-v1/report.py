"""Compare on the same eligible prompts, with the upstream definitions of top 1 and 5."""

from pathlib import Path
import csv
import json
import hashlib
from statistics import mean, median
from math import comb

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "outputs/kv-edge-swap-v1"
OLD = ROOT / "outputs/live-kv-v1/qwen/stock"
ITEMS = json.loads(
    (
        Path(__file__).resolve().parents[2]
        / "third_party/jpp_lens/data/jlens/experiments/probe-swap.json"
    ).read_text()
)["items"]
METHODS = [
    "vanilla",
    "selected_dense",
    "current",
    "attention",
    "both",
    "random_token",
    "random_layer",
    "remove",
]
GRID = [0.5, 1.0, 2.0, 4.0]
KEYS = [(m, k) for m in METHODS for k in (GRID if m != "remove" else [None])]


def write(filename, rows):
    if not rows:
        return
    with (OUT / filename).open("w", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
        )
        w.writeheader()
        w.writerows(rows)


def load():
    data, prompts, trials, audits = {}, [], [], []
    sha = hashlib.sha256((HERE / "edge.py").read_bytes()).hexdigest()
    for f in sorted((OUT / "qwen").glob("???.json")):
        d = json.loads(f.read_text())
        idx = d["index"]
        item = ITEMS[idx]
        old = json.loads((OLD / f.name).read_text())
        assert idx == int(f.stem) and idx not in data
        assert d["name"] == item["name"] == old["item"]
        assert d["prompt"] == item["prompt"] and d["sha256"] == sha
        rec = dict(
            index=idx,
            name=d["name"],
            prompt=d["prompt"],
            concept=item["intermediate"],
            replace_by=item["swap_to"],
            original_answer=item["answer"],
            swap_answer=item["swap_answer"],
            skip=d["skip"],
            length=len(d["tokens"]),
        )
        prompts.append(rec)
        if "selected" in d:
            s = d["selected"]
            t = len(d["tokens"]) - 1
            assert len(s["pair_coords"]) == len(s["pair_ranks"]) == 1000
            assert len({tuple(c) for c in s["pair_coords"]}) == 1000
            assert s["winner"] == s["pair_ranks"].index(min(s["pair_ranks"]))
            assert s["pair_coords"][s["winner"]] == [s["i"], s["j"], s["lag"]]
            assert s["p"] == t - s["lag"] and 0 <= s["p"] < t and 0 <= s["random_p"] < t
            assert s["p"] != s["random_p"] and s["j"] != s["random_j"]
            assert all(
                0 <= a < 63 and b in range(3, 63, 4) and 0 < lag <= t
                for a, b, lag in s["pair_coords"]
            )
            rec.update({k: v for k, v in s.items() if not isinstance(v, list)})
            rec.update(min_cosine=min(d["reconstruction_cosines"]))
        prev = {r["scale"]: r for r in old["rows"] if r["lens"] == "jpp-vanilla-start1"}
        assert bool(d["rows"]) == bool(prev), (idx, d["skip"], bool(prev))
        if not d["rows"]:
            continue
        clean = d["clean"]
        rec.update({"clean_" + k: v for k, v in clean.items()})
        rec.update(
            eligible1=int(clean["original_rank"] == 1),
            eligible5=int(clean["original_rank"] == 1 and clean["swap_rank"] > 5),
        )
        cols = {(r["method"], r["scale"]): r for r in d["rows"]}
        assert set(cols) == set(KEYS) and len(cols) == len(d["rows"])
        data[idx] = rec, cols
        for (m, k), r in cols.items():
            e = r["edge"]
            if e:
                assert e["layer"] == (s["random_j"] if m == "random_layer" else s["j"])
                assert e["position"] == (
                    s["random_p"] if m == "random_token" else s["p"]
                )
            if m == "vanilla":
                p = prev[k]
                assert r["residual_layers"] == p["layers"] and p["positions"] == t
                audits.append(
                    dict(
                        index=idx,
                        name=d["name"],
                        scale=k,
                        clean_original_old=p["clean_baseline_word_rank"],
                        clean_original_new=clean["original_rank"],
                        clean_swap_old=p["clean_success_word_rank"],
                        clean_swap_new=clean["swap_rank"],
                        rank_old=p["success_word_rank"],
                        rank_new=r["swap_rank"],
                        eligible_old=int(p["clean_baseline_word_rank"] == 1),
                        eligible_new=rec["eligible1"],
                        hit_old=int(p["success_word_rank"] == 1),
                        hit_new=int(r["swap_rank"] == 1),
                    )
                )
            shift = r["gap"] - clean["gap"] if clean["gap"] is not None else None
            trials.append(
                dict(
                    index=idx,
                    name=d["name"],
                    eligible1=rec["eligible1"],
                    eligible5=rec["eligible5"],
                    clean_first=clean["first_word"],
                    clean_original_rank=clean["original_rank"],
                    clean_swap_rank=clean["swap_rank"],
                    clean_gap=clean["gap"],
                    delta_gap=shift,
                    **{key: v for key, v in r.items() if key != "edge"},
                    **{"edge_" + key: v for key, v in e.items()},
                )
            )
    if not prompts:
        raise SystemExit("Waiting for first results")
    print(
        "items",
        len(prompts),
        "evaluated",
        len(data),
        "skips",
        [(r["name"], r["skip"]) for r in prompts if r["skip"]],
    )
    for col in ("clean_original", "clean_swap", "rank", "eligible", "hit"):
        print(
            col,
            sum(r[col + "_old"] != r[col + "_new"] for r in audits),
            "differences in",
            len(audits),
            "vs archived vanilla",
        )
    write("prompts.csv", prompts)
    write("trials.csv", trials)
    write("vanilla-check.csv", audits)
    return data, len(prompts)


def summary(data, total):
    ids = [idx for idx, (r, c) in data.items() if r["eligible1"]]
    if not ids:
        return
    print("eligible", len(ids), "top5", sum(data[i][0]["eligible5"] for i in ids))
    print("min_cosine", min(data[i][0]["min_cosine"] for i in data))
    print(
        "ties",
        sum(data[i][0]["n_tied"] > 1 for i in ids),
        "of",
        len(ids),
        "median tie count",
        median(data[i][0]["n_tied"] for i in ids),
    )

    def get(i, m, k):
        return data[i][1][m, k]

    def hit(i, m, k):
        return get(i, m, k)["swap_rank"] == 1

    groups = {
        "all": lambda s: True,
        "recall10": lambda s: s["source_rank"] <= 10,
        "winning_pair_only": lambda s: (
            s["source_rank"] <= 10 < min(s["current_rank"], s["attention_rank"])
        ),
        "no_sampled_singleton": lambda s: (
            s["source_rank"] <= 10 < min(s["best_current"], s["best_attention"])
        ),
        "current_before_attention": lambda s: s["i"] < s["j"],
        "same_block": lambda s: s["i"] == s["j"],
        "current_after_attention": lambda s: s["i"] > s["j"],
    }
    grid = []
    for name, cond in groups.items():
        group = [i for i in ids if cond(data[i][0])]
        print(name, len(group))
        if not group:
            continue
        five = [i for i in group if data[i][0]["eligible5"]]
        for m, k in KEYS:
            one = sum(hit(i, m, k) for i in group)
            five_hits = sum(get(i, m, k)["swap_rank"] <= 5 for i in five)
            shifts = [get(i, m, k)["gap"] - data[i][0]["clean_gap"] for i in group]
            edge = [get(i, m, k)["edge"] for i in group if get(i, m, k)["edge"]]
            grid.append(
                dict(
                    subset=name,
                    method=m,
                    strength=k,
                    top1=one,
                    eligible1=len(group),
                    top1_pct=round(100 * one / len(group), 2),
                    top5=five_hits,
                    eligible5=len(five),
                    top5_pct=round(100 * five_hits / len(five), 2) if five else None,
                    mean_gap_change=round(mean(shifts), 6),
                    median_gap_change=round(median(shifts), 6),
                    n_original_lost=sum(
                        get(i, m, k)["original_rank"] != 1 for i in group
                    ),
                    n_effective_zero=sum(not e["changed"] for e in edge)
                    if edge
                    else None,
                    median_edge_delta_norm=median(e["effective_norm"] for e in edge)
                    if edge
                    else None,
                )
            )
    write("grid.csv", [r for r in grid if r["subset"] == "all"])
    write("subsets.csv", grid)
    for m in METHODS:
        r = [a for a in grid if a["subset"] == "all" and a["method"] == m]
        print(m, [(a["top1"], a["top5"], round(a["mean_gap_change"], 3)) for a in r])
    paired = []
    for k in GRID:
        for comparator in METHODS:
            if comparator in ("both", "remove"):
                continue
            gains = [i for i in ids if hit(i, "both", k) and not hit(i, comparator, k)]
            losses = [i for i in ids if hit(i, comparator, k) and not hit(i, "both", k)]
            n = len(gains) + len(losses)
            p = min(
                1.0,
                2
                * sum(comb(n, j) for j in range(min(len(gains), len(losses)) + 1))
                / (2**n),
            )
            differences = [
                get(i, "both", k)["gap"] - get(i, comparator, k)["gap"] for i in ids
            ]
            paired.append(
                dict(
                    strength=k,
                    reference=comparator,
                    joint_gains=len(gains),
                    joint_losses=len(losses),
                    total=len(ids),
                    exact_mcnemar_p=p,
                    mean_paired_gap=mean(differences),
                    median_paired_gap=median(differences),
                    gains="|".join(data[i][0]["name"] for i in gains),
                    losses="|".join(data[i][0]["name"] for i in losses),
                )
            )
        print(
            "joint only vs both single edits",
            k,
            [
                data[i][0]["name"]
                for i in ids
                if hit(i, "both", k)
                and not hit(i, "current", k)
                and not hit(i, "attention", k)
            ],
        )
    write("paired.csv", paired)
    if total == 90:
        print("COMPLETE")


if __name__ == "__main__":
    summary(*load())
