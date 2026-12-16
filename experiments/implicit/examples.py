"""Build the self-contained viewer, cross-checking displayed choices with the CSVs."""

import csv, json, sys
from country_gate import retell
from analysis import REPORT, OUT, S, HERE, read


def reference(table, field, **where):
    out = {}
    with (REPORT / (table + ".csv")).open() as fp:
        for r in csv.DictReader(fp):
            if all(r[k] == v for k, v in where.items()):
                out[r["model"], r["item"], r["method"], r.get("training", "active")] = (
                    int(r[field])
                )
    return out


def build(draft=False):
    tests = read(S / "held.json")
    keys = ["olmo", "qwen", "gemma"]
    if draft:
        keys = keys[:1]
        tests += read(S / "voice.json")
    else:
        tests += read(S / "voice.json")
    packed = {
        r["id"]: dict(
            id=r["id"],
            s=r["split"],
            p=r["prompt"],
            a=r["city_a"],
            b=r["city_b"],
            gold=[w.lower() for w in r["roles"]],
            pred={},
        )
        for r in tests
    }
    match = reference("country_sentences", "hit", backend="volta", distinct="True")
    orth = reference("voice_trials", "hit", geometry="orthogonal", selector="filtered")
    if (REPORT / "voice_trials.csv").exists():
        match.update(
            reference("voice_trials", "hit", geometry="standard", selector="filtered")
        )

    def append(tag, model, method, a, b, roles):
        for key, (rev, verb) in roles.items():
            f, s = (b, a) if rev else (a, b)
            result = retell(
                dict(subject10=f, object10=s, reverse=rev, words=["", verb, ""])
            )
            assert int(result == packed[tag]["gold"]) == match[model, tag, method, key]
        packed[tag]["pred"].setdefault(model, {})[method] = dict(a=a, b=b, r=roles)

    for m in keys:
        base = OUT / "implicit-v1-volta" / m
        for method in ("Prefix", "J++", "final"):
            for p in read(base / "delegations" / (method + ".json")):
                if p["id"] not in packed:
                    continue
                a, b = p["subject10"], p["object10"]
                if p["reverse"]:
                    a, b = b, a
                append(
                    p["id"], m, method, a, b, {"active": [p["reverse"], p["words"][1]]}
                )

            x = read(base / "voice" / (method + ".json"))
            for i, row in enumerate(x["slots"]["standard"]):
                append(
                    row["id"],
                    m,
                    method,
                    row["first"],
                    row["second"],
                    {k: v[i] for k, v in x["verbs"].items()},
                )
                projected = x["slots"]["orthogonal"][i]
                assert projected["first"] == row["first"]
                a, b = row["first"], projected["second"]
                stored = packed[row["id"]]["pred"][m][method]
                stored["sub"] = b
                for f, (rev, verb) in stored["r"].items():
                    l, t = (b, a) if rev else (a, b)
                    result = retell(
                        dict(subject10=l, object10=t, reverse=rev, words=["", verb, ""])
                    )
                    assert (
                        int(result == packed[row["id"]]["gold"])
                        == orth[m, row["id"], method, f]
                    )
        for file in sorted((base / "flip").glob("[0-9]*.json")):
            record = read(file)
            if "skip" in record:
                continue
            answers = record["answers"]
            all_clean = [
                a["outputs"]["base"]["ranks"][d][d ^ q] == 1
                and a["outputs"]["base"]["ranks"][d][1 - (d ^ q)] > 1
                for d in (0, 1)
                for q, a in enumerate(answers)
            ]
            rel = [
                a["outputs"]["base"]["ranks"][d][d ^ q]
                < a["outputs"]["base"]["ranks"][d][1 - (d ^ q)]
                for d in (0, 1)
                for q, a in enumerate(answers)
            ]
            for d in (0, 1):
                obj = packed[record["case"]["key"] + "-" + str(d)]
                assert obj["p"] == record["case"]["text"][d]
                data = obj.setdefault("effect", {})
                data[m] = dict(
                    clean=all(all_clean),
                    relative=all(rel),
                    early=answers[0]["early"] + 1,
                    late=answers[0]["late"] + 1,
                    questions=record["case"]["questions"],
                    countries=record["case"]["countries"][:: 1 - 2 * d],
                    ranks={
                        key: [
                            a["outputs"][key]["ranks"][d][j ^ d]
                            for a in answers
                            for j in [0, 1]
                        ]
                        for key in answers[0]["outputs"]
                    },
                )
    assert all(len(r["pred"]) == len(keys) for r in packed.values())
    data = dict(
        records=list(packed.values()),
        names=list(read(S / "countries.json").values()),
        models=keys,
    )
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    path = (HERE.parents[1] / "tmp/pdfs" if draft else REPORT) / "examples.html"
    path.write_text(
        (HERE / "examples.html").read_text().replace("__RECORDS__", payload)
    )
    print(
        "Example viewer checked", len(packed), "prompts", path.stat().st_size, "bytes"
    )


if __name__ == "__main__":
    build("--draft" in sys.argv)
