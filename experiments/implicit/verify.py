"""Require all planned primary cohorts before releasing the research note."""

from analysis import HERE, S, OUT, REPORT, read, get, save_csv
from hashlib import sha256
import csv


def check(m, backend, count, lists):
    suffix = "" if backend == "native" else "-volta"
    d = OUT / ("implicit-v1" + suffix) / m
    if m == "gemma":
        manifest = read(d / "split.json")
        pool = manifest["dev"] + manifest["fit"]
        heads = read(d / "heads.json")[:lists]
    else:
        src = HERE / "frozen/benchmark" / m
        pool = read(src / "calibration.json")["cases"]
        heads = read(src / "heads.json")
        weights = HERE / "frozen/weights"
        assert (
            sha256((weights / (m + ".safetensors")).read_bytes()).hexdigest()
            == read(weights / (m + ".json"))["sha256"]
        )
    assert len(set(map(tuple, heads))) == len(heads) == lists
    trained = {tuple(x["ids"]) for x in pool}
    output = dict(
        model=m,
        backend=backend,
        lists=lists,
        blocks=len({j for j, h in heads}),
        calibration_records=len(pool),
        unique_calibration_inputs=len(trained),
    )
    for task, n in [
        ("test", count),
        ("official", 55 if m == "olmo" else 54),
        ("extra", 791),
        ("contrast", 80 if m == "olmo" else 34),
        ("same_test", 96 if m == "olmo" else 42),
        ("swap_original", 90),
        ("swap_more", 432),
        ("suppression", 440),
        ("donor", 216),
        ("double", 432),
        ("cross", 174),
        ("roleswap", 144),
    ]:
        # The two arithmetic controls on OLMo were run on native hardware.
        if m == "olmo" and backend == "volta" and task in ("contrast", "same_test"):
            continue
        rows = get(d / task)
        assert len(rows) == n, (m, backend, task, n, len(rows))
        output[task] = len(rows)
        if task in ("official", "test", "contrast", "same_test", "extra"):
            for r in rows:
                ids = r["ids"] if task == "extra" else r["case"]["ids"]
                assert tuple(ids) not in trained
                if task == "extra":
                    for w in r["keep"]:
                        assert not set(r["accepted"][w]) & set(ids)
                if "methods" in r:
                    assert r["cosine"] > 0.98
                    for key in ("J++", "Prefix"):
                        for a in r["methods"][key]:
                            assert len(a) == lists and min(a) > 0
        if task in ("swap_original", "swap_more"):
            clean = [v for v in rows if "conditions" in v]
            output[task + "_eligible"] = len(clean)
            assert task != "swap_more" or len(clean) >= 60
            for r in clean:
                assert r["clean"]["original"] == 1
                z = r["conditions"]
                assert z["source"]["sites"] == z["shuffle"]["sites"] <= 50
                assert all(
                    set(t["grid"]) == {"0.5", "1.0", "2.0", "4.0", "8.0"}
                    for t in z.values()
                )
        if task == "suppression":
            assert all("skip" not in r for r in rows)
            assert len({r["topic"]["name"] for r in rows}) == 22
            for r in rows:
                assert len(r["conditions"]) == 4
                for k, v in r["conditions"].items():
                    assert v["ids"][-len(r["copied"]) :] == r["copied"]
                    assert all(
                        len(a) == lists for mtx in v["clean"].values() for a in mtx
                    )
    for task in ["sentence", "factor", "novel", "lexical", "delegations"]:
        assert (d / task / "metrics.json").is_file()
    for name, n in [
        ("factor", 1440),
        ("delegations", 1168 if backend == "volta" or m == "gemma" else 792),
    ]:
        preds = read(
            d / name / ("Prefix-calibrated.json" if name == "factor" else "Prefix.json")
        )
        assert n == len(preds) == len(set(x["id"] for x in preds))
        output[name + "_test"] = n
    if backend == "volta":
        ft = read(d / "voice/done.json")
        assert (
            ft["n"] == 792
            and ft["test"] == sha256((S / "voice.json").read_bytes()).hexdigest()
        )
        trials = sorted((d / "flip").glob("[0-9]*.json"))
        assert len(trials) == 66
        output["voice_test"] = ft["n"]
        output["role_reversals"] = len(trials)
        for trial in trials:
            r = read(trial)
            if "skip" in r:
                continue
            a, b = r["answers"]
            assert len(a["outputs"]) == len(b["outputs"]) == 9
            assert a["control"] == b["control"] and a["heads"] == b["heads"]
            assert set(r["terms"]).isdisjoint(a["control"]) and r["stop"] > max(
                r["terms"]
            )
            assert len(r["terms"]) == len(a["control"])
            selected = {(int(j), h) for j, (hs, null) in a["heads"].items() for h in hs}
            assert selected == set(map(tuple, heads))
        with (REPORT / "voice.csv").open() as fs:
            table = [x for x in csv.DictReader(fs) if x["model"] == m]
        assert len(table) == 108 and all(
            int(x["n"]) == 264 and int(x["pairs"]) == 132 for x in table
        )
        with (REPORT / "event_edits.csv").open() as fs:
            for row in csv.DictReader(fs):
                if (
                    row["model"] == m
                    and row["arm"] == "base"
                    and row["subset"] != "all"
                ):
                    assert int(row["joint"]) == int(row["joint_relative"]) == 0
    return output


def verify():
    items = [
        check("olmo", "native", 227, 31),
        check("olmo", "volta", 227, 31),
        check("qwen", "volta", 329, 63),
        check("gemma", "volta", 243, 59),
        check("gemma", "native", 243, 59),
    ]
    with (REPORT / "rank_support.csv").open() as fp:
        rank = list(csv.DictReader(fp))
    with (REPORT / "distractors.csv").open() as fp:
        for v in csv.DictReader(fp):
            if v["subset"] != "all":
                continue
            for k, c in [("strict", "both_strict"), ("ties", "both_with_ties")]:
                row = next(
                    r
                    for r in rank
                    if r["model"] == v["model"]
                    and r["backend"] == v["backend"]
                    and r["method"] == v["method"]
                    and r["task"] == "cities"
                    and r["rule"] == k
                )
                assert row["wins"] == v[c] and row["n"] == v["pairs"]
    save_csv("checks", items)
    print("All primary cohorts passed", len(items))


if __name__ == "__main__":
    verify()
