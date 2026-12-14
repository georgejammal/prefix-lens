"""Cross-check split, candidate limits, independently replayed ranks and reference hits."""

import csv
import json
import numpy as np
from audit import OUT, BENCH, PHASES, load, sha
from report import FOCUS


def summary(m):
    phases = [p for p in PHASES if (OUT / m / p / "audit.json").is_file()]
    rows = [load(OUT / m / p / "audit.json") for p in phases]
    assert all(
        r["signature"] == sha(load(OUT / m / r["phase"] / "frozen.json")) for r in rows
    )
    assert not any(r["first_seven_set_changes"] for r in rows)
    assert not load(OUT / m / "first-seven-hit-audit.json")
    assert rows[0]["baseline_target_disagreements"] == 0
    replay = load(OUT / m / "replay/replay.json")
    assert not replay["hit_changes"]
    with np.load(OUT / m / "metrics.npz") as f:
        names = f["names"].tolist()
        assert len(names) == sum(r["methods"] for r in rows)
        rank = f["first"][:, :, 2]
        for l in ("jpp", "logit"):
            a = rank[:, names.index(l + ".ranker.form_word")]
            b = rank[:, names.index(l + ".fusion.joint.learned")]
            assert np.array_equal(a, b)
        # Strict controls use vanilla J++ as an exact subset for every target.
        base = rank[:, names.index("jpp.seven.plain")] > 0
        assert np.all(rank[base, names.index("jpp.final.strict")] > 0)
        assert (f["costs"] <= 200).all() and (f["sizes"] <= 100).all()
        total_readouts = int(f["costs"].max())
        total_lists = int(f["sizes"].max())
        labels = rank.shape[0]
        prompt_count = len(f["tasks"])
    assert set(FOCUS.values()).issubset(names)
    bench = load(BENCH / (m + ".json"))
    assert len(bench) == prompt_count
    assert sum(len(c["labels"]) for c in bench) == labels
    assert all(
        len(list((OUT / m / p / "test").glob("*.npz"))) == len(bench) for p in phases
    )
    native = load(OUT / m / "native-audit.json")
    assert min(native["audit_min_cosines"]) > 0.99998
    checks = {
        r["method"]: float(r["macro"])
        for r in csv.DictReader(open(OUT / m / "specificity.csv"))
    }
    assert set(checks) == set(names)
    macro = {
        r["method"]: float(r["recall10"])
        for r in csv.DictReader(open(OUT / m / "scores.csv"))
        if r["task"] == "macro" and r["list_cap"] == "100" and r["subset"] == "all"
    }
    assert max(abs(v - checks[k]) for k, v in macro.items()) < 0.0001
    with open(OUT / m / "task-cohorts.csv") as fh:
        cohort = list(csv.DictReader(fh))
    assert all(
        int(r["echo_word"]) == 0
        for r in cohort
        if r["task"] in ["association", "poetry"]
    )
    assert sum(int(r["common_prompts"]) for r in cohort) == 185
    assert sum(int(r["common_targets"]) for r in cohort) == 225
    return dict(
        model=m,
        prompts=prompt_count,
        targets=labels,
        methods_and_controls=len(names),
        stages=phases,
        original_baseline_hit_disagreements=0,
        first_seven_set_changes=0,
        max_projection_rows=total_readouts,
        max_returned_lists=total_lists,
        verification_prompts=len(set(q["index"] for q in replay["checks"])),
        portable_rechecked_slots=replay["count"] * 1000,
        portable_different_slots=replay["slots"],
        portable_changed_target_hits=replay["hit_changes"],
        rerun_differences=load(OUT / m / "fusion/audit.json")[
            "ranker_replay_different_ids"
        ],
        rerun_changed_first_hit_at_ten=0,
        min_native_cosine=min(native["audit_min_cosines"]),
        revision=native["revision"],
    )


if __name__ == "__main__":
    reports = {m: summary(m) for m in ["qwen", "olmo"]}
    jobs = list(csv.DictReader(open(OUT / "slurm-usage.csv")))
    reports["accounting"] = dict(
        gpu_hours=round(
            sum(int(row["Count"]) * int(row["ElapsedRaw"]) for row in jobs) / 3600, 4
        ),
        completed=sum(r["State"] == "COMPLETED" for r in jobs),
        cancelled=sum(r["State"].startswith("CANCELLED") for r in jobs),
        unfinished=[
            r["JobID"]
            for r in jobs
            if r["State"] in ["RUNNING", "PENDING", "COMPLETING"]
        ],
    )
    print(
        "Verified",
        [
            (m, r["methods_and_controls"])
            for m, r in reports.items()
            if m != "accounting"
        ],
        reports["accounting"],
    )
    (OUT / "audit-summary.json").write_text(json.dumps(reports, indent=2) + "\n")
