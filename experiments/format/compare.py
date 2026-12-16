"""Cross-check the paired runs and separate changing the prompt from changing the filter."""

import csv
import hashlib
import json
import re
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "outputs/format-audit-v1"
OLD = ROOT / "outputs/implicit-v1"
FROZEN = ROOT / "work/implicit-v1/frozen/benchmark"
EVAL = ROOT / "work/jpp_lens/data/jlens/evaluations"
SOURCE = ROOT / "work/implicit-v1/srcdata"
MODELS = ("olmo", "qwen", "gemma")
TASKS = ("poetry", "multihop", "multilingual", "typo", "association", "order-ops")
LENSES = ("J++", "Prefix")
READERS = ("raw", "trim")
GRADES = {
    "qwen": EVAL / "model_correctness.csv",
    "olmo": ROOT / "outputs/results/R1/Olmo-3-7B-Instruct/correctness.csv",
    "gemma": OLD / "gemma/correct.csv",
}


def js(p):
    return json.loads(p.read_text())


def write(name, rows):
    if not rows:
        return
    with (D / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def hash_ids(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def pct(x):
    return round(100 * x, 4) if x is not None else None


def whole(text, target, remove_tag=False):
    """Only allow the exact first word after whitespace and optionally one emphasis tag."""
    if text is None or not target:
        return None
    text = text.lstrip()
    if remove_tag:
        text = re.sub(r"^<(?:em|strong|b|i)>", "", text, count=1).lstrip()
    return bool(re.match(re.escape(target) + r"(?![\w'-])", text))


def starts(text, target):
    s = text.lstrip()
    return bool(s) and target.strip().startswith(s)


def load_model(kind, partial=False):
    out = D / kind
    records = []
    if not (out / "settings.json").exists():
        if partial:
            return records
        raise ValueError(f"{kind} has not started")
    info = js(out / "settings.json")
    assert info["model"] == kind and not info["applied_template"]
    n = info["layers"]
    assert n == {"qwen": 63, "olmo": 31, "gemma": 59}[kind]
    heads = js((OLD if kind == "gemma" else FROZEN) / kind / "heads.json")[:n]
    assert info["heads"] == heads
    audit = {(r["task"], r["item"]): r for r in js(D / f"{kind}-inputs.json")}
    archive = {}
    for section in ["test", "official"]:
        for f in (OLD / kind / section).glob("*.json"):
            saved = js(f)
            key = (
                saved["case"]["task"] if section == "test" else "order-ops",
                saved["case"]["item"],
            )
            archive[key] = saved
    grades = {}
    for task, name, grade in list(csv.reader(GRADES[kind].read_text().splitlines()))[
        1:
    ]:
        if grade:
            grades[task, name] = grade == "True"
    for task in TASKS:
        orig = {it["name"]: it for it in js(EVAL / f"lens-eval-{task}.json")["items"]}
        cases = [it for f in sorted(out.glob(f"{task}.*.json")) for it in js(f)]
        assert len(cases) == len({i["item"] for i in cases})
        if not partial:
            assert set(orig) == {i["item"] for i in cases}
        for r in cases:
            name = r["item"]
            key = (task, name)
            a = audit[key]
            assert (
                r["task"] == task
                and r["target"] == a["target"]
                and a["labels"] == r["labels"]
                and r["has_space"] == a["space"]
            )
            pre = orig[name]
            terms = (
                [pre["intermediates"][0]]
                if task == "order-ops" and pre["intermediates"][0] in r["labels"]
                else list(r["labels"])
                if task != "order-ops"
                else []
            )
            assert (key in archive) == (a["old_test"] or a["old_math"])
            if key in archive:
                assert not a["excluded"] and terms
            obj = {
                k: a[k]
                for k in (
                    "model",
                    "task",
                    "item",
                    "target",
                    "space",
                    "read_changed",
                    "excluded",
                    "old_test",
                    "old_math",
                )
            }
            obj.update(
                n_terms=len(terms), archived_grade=grades.get(key), prompt=pre["prompt"]
            )
            for mode in READERS:
                z = r[mode]
                assert hash_ids(z["ids"]) == a[mode + "_hash"], (
                    key,
                    mode,
                    "tokenization",
                )
                assert hash_ids(z["ids"][: 1 + z["position"]]) == a[mode + "_prefix"]
                assert z.get("stable") == a[mode + "_boundary"]
                if r["target"]:
                    assert starts(z["pred"], r["target"]) == z["grade"]
                    assert starts(z["native"], r["target"]) == z["native_grade"]
                for what in (
                    "pred",
                    "pred_id",
                    "native",
                    "native_id",
                    "gen_first",
                    "gen_grade",
                    "gen_text",
                    "grade",
                    "native_grade",
                    "logit_diff",
                    "generation_error",
                    "stable",
                ):
                    obj[mode + "_" + what] = z.get(what)
                obj[mode + "_gen_id"] = z["gen_ids"][0] if "gen_ids" in z else None
                obj[mode + "_exact"] = whole(z.get("gen_text"), r["target"])
                obj[mode + "_html_exact"] = whole(z.get("gen_text"), r["target"], True)
                for method in LENSES:
                    if r["labels"]:
                        assert len(z["ranks"][method]) == len(r["labels"])
                        assert all(
                            len(t) == n and min(t) >= 1 for t in z["ranks"][method]
                        )
                    ranks = [
                        min(z["ranks"][method][list(r["labels"]).index(w)])
                        for w in terms
                    ]
                    obj[mode + "_" + method] = (
                        mean(int(v <= 10) for v in ranks) if ranks else None
                    )
                    obj[mode + "_" + method + "_ranks"] = " ".join(map(str, ranks))
            for method in LENSES:
                obj["archive_" + method] = (
                    archive[key]["recall"][method] if key in archive else None
                )
            if not r["has_space"]:
                assert r["raw"] == r["trim"]
            if not a["read_changed"]:
                assert r["raw"]["ranks"] == r["trim"]["ranks"]
            records.append(obj)
    if not partial:
        assert (out / "done.json").exists() and len(records) == 551
    return records


def by(rows, key):
    return [x for x in rows if x[key]]


def grades_summary(rr, subset="all"):
    m, t = rr[0]["model"], rr[0]["task"]
    p = by(rr, "space") if subset == "space" else rr
    if not p or not p[0]["target"]:
        return None
    raw = sum(x["raw_grade"] for x in p)
    trim = sum(x["trim_grade"] for x in p)
    add = sum(not x["raw_grade"] and x["trim_grade"] for x in p)
    lost = sum(x["raw_grade"] and not x["trim_grade"] for x in p)
    assert trim - raw == add - lost
    old = [x for x in p if x["archived_grade"] is not None]
    return {
        "model": m,
        "task": t,
        "subset": subset,
        "total": len(p),
        "spaces": len(by(p, "space")),
        "archive": len(by(old, "archived_grade")) if old else None,
        "raw": raw,
        "trim": trim,
        "gained": add,
        "lost": lost,
        "changed_first": sum(x["raw_pred_id"] != x["trim_pred_id"] for x in p),
        "archive_deviations": sum(x["raw_grade"] != x["archived_grade"] for x in old),
        "raw_word": len(by(p, "raw_exact")),
        "trim_word": len(by(p, "trim_exact")),
        "raw_allow_emphasis": len(by(p, "raw_html_exact")),
        "trim_allow_emphasis": len(by(p, "trim_html_exact")),
        "raw_emphasis": sum(
            x["raw_pred"] in ("<em>", "<b>", "<strong>", "<i>") for x in p
        ),
        "trim_emphasis": sum(
            x["trim_pred"] in ("<em>", "<b>", "<strong>", "<i>") for x in p
        ),
    }


def parity(rows):
    p = [
        (r, key)
        for r in rows
        if r["target"]
        for key in (READERS if r["space"] else ("raw",))
    ]
    g = [(r, k) for r, k in p if r[k + "_gen_id"] is not None]
    existing = [r for r in rows if r["old_test"]]
    return {
        "model": rows[0]["model"],
        "prompts": len(rows),
        "distinct_checks": len(p),
        "native_same": sum(r[k + "_native_id"] == r[k + "_pred_id"] for r, k in p),
        "native_grade_same": sum(
            r[k + "_native_grade"] == r[k + "_grade"] for r, k in p
        ),
        "generated": len(g),
        "generated_same": sum(r[k + "_gen_id"] == r[k + "_pred_id"] for r, k in g),
        "generated_grade_same": sum(
            r[k + "_gen_grade"] == r[k + "_grade"] for r, k in g
        ),
        "exact_logits": sum(r[k + "_logit_diff"] == 0 for r, k in p),
        "tests": len(existing),
        "changed_jpp": sum(x["archive_J++"] != x["raw_J++"] for x in existing),
        "changed_prefix": sum(x["archive_Prefix"] != x["raw_Prefix"] for x in existing),
    }


def gemma_overlap(rows):
    """Compare the two independent native runs on the same poetry prefixes."""
    prior = {
        x["item"]: x for x in js(D.parent / "gemma-poetry-audit" / "predictions.json")
    }
    overlap = []
    for r in rows:
        if r["task"] != "poetry":
            continue
        old = prior[r["item"]]
        assert old["target"] == r["target"]
        for mode in READERS if r["space"] else ("raw",):
            a = old[mode]
            overlap.append(
                {
                    "item": r["item"],
                    "format": mode,
                    "grade_exact": a["grade_ok"] == r[mode + "_grade"],
                    "top1_exact": a["grade_id"] == r[mode + "_pred_id"],
                    "greedy_exact": a["gen_text"] == r[mode + "_gen_text"],
                }
            )
    assert len(overlap) == 195
    return overlap


def cohorts(rows):
    """Use the old exclusions in every arm, including newly eligible prompts."""
    scored = [r for r in rows if r["n_terms"] and not r["excluded"]]

    def keep(r, k):
        return r["target"] is None or r[k + "_grade"]

    return {
        "archive": [r for r in scored if r["old_test"] or r["old_math"]],
        "raw": [r for r in scored if keep(r, "raw")],
        "trim": [r for r in scored if keep(r, "trim")],
        "both": [r for r in scored if keep(r, "raw") and keep(r, "trim")],
        "all": scored,
        "spaces": [r for r in scored if r["space"]],
    }


def sensitivity(rows):
    """Keep the two lens comparisons on identical items within each task and protocol."""
    sets = {
        task: cohorts([r for r in rows if r["task"] == task])
        for task in TASKS
        if task != "order-ops"
    }
    for name, cohort, mode in [
        ("Archived results", "archive", "archive"),
        ("Replay on archived items", "archive", "raw"),
        ("Original filter", "raw", "raw"),
        ("Trimmed filter", "trim", "trim"),
        ("Fixed set, original", "all", "raw"),
        ("Fixed set, trimmed", "all", "trim"),
    ]:
        groups = [group[cohort] for group in sets.values() if group[cohort]]
        values = [
            mean(mean(r[mode + "_" + method] for r in group) for group in groups)
            for method in LENSES
        ]
        yield {
            "model": rows[0]["model"],
            "protocol": name,
            "tasks": len(groups),
            "n": sum(map(len, groups)),
            "jpp": pct(values[0]),
            "prefix": pct(values[1]),
            "gain_pp": pct(values[1] - values[0]),
        }


def lens_summary(rows):
    m, t = rows[0]["model"], rows[0]["task"]
    for condition, items in cohorts(rows).items():
        res = {
            "model": m,
            "task": t,
            "cohort": condition,
            "n": len(items),
            "n_changed": sum(r["read_changed"] for r in items),
        }
        for method in LENSES:
            for mode in READERS:
                vals = [x[mode + "_" + method] for x in items]
                res[method + "_" + mode] = pct(mean(vals)) if vals else None
            res[method + "_items_gained"] = sum(
                x["trim_" + method] > x["raw_" + method] for x in items
            )
            res[method + "_items_lost"] = sum(
                x["trim_" + method] < x["raw_" + method] for x in items
            )
        yield res


def run(partial=False):
    final = []
    eligibility = []
    comparisons = []
    checks = []
    macros = []
    for kind in MODELS:
        rows = load_model(kind, partial)
        if not rows:
            continue
        final.extend(rows)
        check = parity(rows)
        if not partial:
            macros.extend(sensitivity(rows))
            if kind == "gemma":
                write("gemma_overlap.csv", gemma_overlap(rows))
        checks.append(check)
        print(check)
        for task in TASKS:
            rr = [x for x in rows if x["task"] == task]
            if not rr:
                continue
            for sub in ("all", "space"):
                y = grades_summary(rr, sub)
                if y:
                    eligibility.append(y)
                    if sub == "all":
                        print(
                            kind,
                            task,
                            y["total"],
                            y["raw"],
                            y["trim"],
                            "gained/lost",
                            y["gained"],
                            y["lost"],
                            "archive diffs",
                            y["archive_deviations"],
                        )
            comparisons.extend(lens_summary(rr))
    if partial:
        return
    assert len(final) == 551 * 3
    for x in final:
        # JSON strings preserve the leading and trailing spaces in the CSV.
        for k, v in x.items():
            if isinstance(v, str) and (
                k == "prompt" or k.endswith(("_text", "_pred", "_native", "_first"))
            ):
                x[k] = json.dumps(v, ensure_ascii=False)
    write("per_prompt.csv", final)
    write("completion_grades.csv", eligibility)
    write("recall.csv", comparisons)
    write("validation.csv", checks)
    write("sensitivity.csv", macros)


if __name__ == "__main__":
    import sys

    run("--partial" in sys.argv)
