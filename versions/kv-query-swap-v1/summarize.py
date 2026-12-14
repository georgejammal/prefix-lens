"""Compare frozen pairs on exactly the same J++-eligible prompts."""

from pathlib import Path
from statistics import mean, median
from math import comb
import csv, hashlib, json

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / "outputs"
PREV = BASE / "kv-edge-swap-v1" / "qwen"
OUT = BASE / "kv-query-swap-v1"
GRID = (0.5, 1.0, 2.0, 4.0)
OLD = ("vanilla", "selected_dense", "current", "attention", "both")
NEW = (
    "all_queries",
    "later_only",
    "all_plus_final",
    "i_dense",
    "all_plus_i_dense",
    "all_plus_ij_dense",
)
CONTRASTS = [
    ("all_queries", "attention"),
    ("all_queries", "later_only"),
    ("all_plus_final", "both"),
    ("all_plus_final", "current"),
    ("all_plus_i_dense", "i_dense"),
    ("all_plus_ij_dense", "selected_dense"),
    ("all_plus_i_dense", "vanilla"),
    ("all_plus_ij_dense", "vanilla"),
]
SHA = hashlib.sha256((HERE / "queries.py").read_bytes()).hexdigest()


def write(file, rows):
    if not rows:
        return
    with (OUT / file).open("w", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
        )
        w.writeheader()
        w.writerows(rows)


def load():
    prompts = []
    comparisons = []
    by_query = []
    output = {}
    audited = 0
    for path in sorted((OUT / "qwen").glob("???.json")):
        d = json.loads(path.read_bytes())
        orig = (PREV / path.name).read_bytes()
        old = json.loads(orig)
        s = old["selected"]
        assert (
            d["sha256"] == SHA
            and d["frozen_record"] == hashlib.sha256(orig).hexdigest()
        )
        assert old["index"] == int(path.stem) == d["index"] and old["name"] == d["name"]
        assert d["skip"] == old["skip"]
        assert all(d[k] == s[k] for k in ("i", "j", "p", "winner"))
        T = d["length"]
        assert T == len(old["tokens"]) and d["p"] == T - 1 - s["lag"]
        rec = dict(
            index=d["index"],
            name=d["name"],
            prompt=old["prompt"],
            source=old["source"],
            target=old.get("target"),
            i=d["i"],
            j=d["j"],
            p=d["p"],
            token=s["earlier_token"],
            final=T - 1,
            queries=T - d["p"],
            source_rank=s["source_rank"],
            skip=d["skip"],
        )
        prompts.append(rec)
        if d["skip"]:
            assert not old["rows"] and not d["rows"]
            continue
        clean = d["clean"]
        assert clean == old["clean"]
        audited += int(d.get("audit", False))
        e1 = clean["original_rank"] == 1
        e5 = e1 and clean["swap_rank"] > 5
        assert len(d["cosines"]) == T - d["p"] and min(d["cosines"]) > 0.97
        rec.update(
            eligible1=int(e1),
            eligible5=int(e5),
            clean_word=clean["first_word"],
            clean_original_rank=clean["original_rank"],
            clean_swap_rank=clean["swap_rank"],
            min_cosine=min(d["cosines"]),
            clean_gap=clean["gap"],
        )
        both = [r for r in old["rows"] if r["method"] in OLD] + d["rows"]
        cols = {(r["method"], r["scale"]): r for r in both}
        assert len(cols) == len(both) and set(cols) == {
            (m, k) for m in OLD + NEW for k in GRID
        }
        output[d["index"]] = rec, cols
        for (m, k), r in cols.items():
            if m in NEW and m != "i_dense":
                edge = r["edge"]
                first = d["p"] + int(m == "later_only")
                assert edge["first"] == first and edge["last"] == T - 1
                assert (edge["key"], edge["block"]) == (d["p"], d["j"])
                assert len(edge["by_query"]) == T - first
                for u, row in enumerate(edge["by_query"], first):
                    c, y, delta, actual, live_change, cos = row
                    if m in ("all_queries", "later_only") or d["i"] >= d["j"]:
                        assert live_change == 0
                    assert cos > 0.97
                    by_query.append(
                        dict(
                            index=d["index"],
                            name=d["name"],
                            method=m,
                            strength=k,
                            eligible1=int(e1),
                            layer=d["j"],
                            source_position=d["p"],
                            query_position=u,
                            query_id=old["tokens"][u],
                            self_query=int(u == d["p"]),
                            final_query=int(u == T - 1),
                            contribution_norm=c,
                            attention_norm=y,
                            desired_shift_norm=delta,
                            realized_shift_norm=actual,
                            relative_shift=actual / y if y else None,
                            change_vs_clean=live_change,
                            reconstruction_cosine=cos,
                        )
                    )
            comparisons.append(
                dict(
                    index=d["index"],
                    name=d["name"],
                    eligible1=int(e1),
                    eligible5=int(e5),
                    method=m,
                    strength=k,
                    previous_run=int(m in OLD),
                    clean_original_rank=clean["original_rank"],
                    clean_swap_rank=clean["swap_rank"],
                    edited_original_rank=r["original_rank"],
                    edited_swap_rank=r["swap_rank"],
                    clean_word=clean["first_word"],
                    edited_word=r["first_word"],
                    gap=r["gap"],
                    shift=r["gap"] - clean["gap"] if clean["gap"] is not None else None,
                )
            )
        if s["lag"] == 1:
            for k in GRID:
                assert (
                    cols["later_only", k]["swap_rank"]
                    == cols["attention", k]["swap_rank"]
                )
    print("done", len(prompts), "scored", len(output), "full audits", audited)
    write("prompts.csv", prompts)
    write("trials.csv", comparisons)
    write("per-query.csv", by_query)
    if len(prompts) == 90:
        assert (
            len(output) == 85 and sum(r["eligible1"] for r, c in output.values()) == 67
        )
        assert sum(r["eligible5"] for r, c in output.values()) == 58
        assert audited == 8
    return output


def summarize(data):
    rows = []
    checks = []
    for group, subset in (
        ("all", lambda r: True),
        ("key_nonzero", lambda r: r["p"] > 0),
        ("key_zero", lambda r: r["p"] == 0),
        ("i_before_j", lambda r: r["i"] < r["j"]),
        ("i_at_or_after_j", lambda r: r["i"] >= r["j"]),
    ):
        one = [n for n, (r, c) in data.items() if r["eligible1"] and subset(r)]
        five = [n for n in one if data[n][0]["eligible5"]]
        if not one:
            continue

        def get(n, m, k):
            return data[n][1][m, k]

        def success(m, k, cutoff=1):
            return {
                n
                for n in (one if cutoff == 1 else five)
                if get(n, m, k)["swap_rank"] <= cutoff
            }

        if group == "all":
            print(
                "eligible",
                len(one),
                len(five),
                "median queries",
                median(data[n][0]["queries"] for n in one),
            )
        for method in OLD + NEW:
            for k in GRID:
                gaps = [get(n, method, k)["gap"] - data[n][0]["clean_gap"] for n in one]
                top1 = len(success(method, k))
                top5 = len(success(method, k, 5))
                rows.append(
                    dict(
                        subset=group,
                        method=method,
                        strength=k,
                        top1=top1,
                        total1=len(one),
                        top1_pct=round(100 * top1 / len(one), 2),
                        top5=top5,
                        total5=len(five),
                        top5_pct=round(100 * top5 / len(five), 2) if five else None,
                        mean_gap_change=mean(gaps),
                        median_gap_change=median(gaps),
                    )
                )
            if group == "all":
                print(method, [(r["top1"], r["top5"]) for r in rows[-4:]])
        if group != "all":
            continue
        for a, b in CONTRASTS:
            for k in GRID:
                da = success(a, k)
                db = success(b, k)
                gains = da - db
                losses = db - da
                n = len(gains) + len(losses)
                p = min(
                    1.0,
                    2
                    * sum(comb(n, j) for j in range(min(len(gains), len(losses)) + 1))
                    / 2**n,
                )
                dgap = [get(t, a, k)["gap"] - get(t, b, k)["gap"] for t in one]
                checks.append(
                    dict(
                        method=a,
                        reference=b,
                        strength=k,
                        eligible=len(one),
                        top1=len(da),
                        baseline=len(db),
                        gained=len(gains),
                        lost=len(losses),
                        shared=len(da & db),
                        exact_p_unadjusted=p,
                        mean_gap_difference=mean(dgap),
                        median_gap_difference=median(dgap),
                        gained_prompts="|".join(
                            data[t][0]["name"] for t in sorted(gains)
                        ),
                        lost_prompts="|".join(
                            data[t][0]["name"] for t in sorted(losses)
                        ),
                    )
                )
    write("grid.csv", [r for r in rows if r["subset"] == "all"])
    write("subsets.csv", rows)
    write("paired.csv", checks)


if __name__ == "__main__":
    summarize(load())
