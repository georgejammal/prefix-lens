"""Summarize released prompts, reciprocal switches, and illustration pairs separately."""

import json
from pathlib import Path
import sys

from cases import CASES, EXAMPLES, METHODS, PAIRS, RELEASE


def summarize(rows, names):
    eligible = [rows[name] for name in names if "ranks" in rows[name]]
    result = {}
    for method in METHODS:
        ranks = [row["ranks"][method] for row in eligible]
        result[method] = dict(
            eligible=len(ranks),
            total=len(names),
            wins=sum(a < b for a, b in ranks),
            ties=sum(a == b for a, b in ranks),
            losses=sum(a > b for a, b in ranks),
            true_top10=sum(a <= 10 for a, b in ranks),
            decoy_top10=sum(b <= 10 for a, b in ranks),
        )
    return result


def pair_result(rows, names):
    result = {}
    for method in METHODS:
        ranks = [rows[name].get("ranks", {}).get(method) for name in names]
        switch = all(a < b for a, b in ranks) if all(ranks) else None
        result[method] = dict(ranks=ranks, switch=switch)
    return dict(names=names, methods=result)


def main(dest):
    models = {}
    for kind in ("qwen", "olmo"):
        rows = {}
        for case in CASES:
            name = case["name"]
            row = json.loads((dest / kind / (name + ".json")).read_text())
            assert row["case"] == case and row["model"] == kind
            rows[name] = row
        models[kind] = rows
    official = [case["name"] for case in RELEASE]
    shared = [
        name
        for name in official
        if all(
            "ranks" in rows[name] and not any(rows[name]["visible"])
            for rows in models.values()
        )
    ]
    results = {}
    for kind, rows in models.items():
        pairs = [pair_result(rows, names) for names in PAIRS]
        switches = {}
        for method in METHODS:
            vals = [p["methods"][method]["switch"] for p in pairs]
            switches[method] = dict(
                correct=vals.count(True), eligible=13 - vals.count(None), total=13
            )
        results[kind] = dict(
            released=summarize(rows, official),
            shared_absent=summarize(rows, shared),
            clean_correct=summarize(
                rows, [k for k in official if rows[k].get("clean_answer_rank") == 1]
            ),
            excluded={k: rows[k]["skip"] for k in official if "skip" in rows[k]},
            reciprocal_switches=switches,
            reciprocal_pairs=pairs,
            examples={k: pair_result(rows, names) for k, names in EXAMPLES.items()},
        )
    out = dest / "report.json"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(results, indent=2) + "\n")
    tmp.replace(out)
    for kind, result in results.items():
        print(
            kind, result["released"], result["reciprocal_switches"], result["examples"]
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
