"""Verify all prompt files and produce prompt-weighted task and macro reports."""

import json
import os
import pandas as pd
from settings import COUNT, REV, RESULTS, RUN

records = []
for model, count in COUNT.items():
    cases = json.loads((RUN / f"{model}.json").read_text())
    seen = set()
    for case in cases:
        i = case["index"]
        obj = json.loads((RESULTS / model / f"{i:03d}.json").read_text())
        assert (
            all(obj[k] == v for k, v in case.items()) and obj["revision"] == REV[model]
        )
        assert set(obj["conditions"]) == {
            l + "-" + s for l in ("logit", "jpp") for s in ("spread", "deep")
        }
        targets = None
        for key, condition in obj["conditions"].items():
            lens, schedule = key.split("-")
            if targets is None:
                targets = set(condition["targets"])
            assert set(condition["targets"]) == targets
            for w, methods in condition["targets"].items():
                assert list(methods) == ["single", "v1", "v2", "v3"]
                rank, budget = float("inf"), 0
                for variant, item in methods.items():
                    assert 1 <= item["rank"] <= rank and item["readouts"] >= budget
                    rank, budget = item["rank"], item["readouts"]
                    assert all(0 <= p < case["length"] for p, l in item["sources"])
                    records.append(
                        dict(
                            model=model,
                            task=case["task"],
                            item=case["item"],
                            uid=case["uid"],
                            target=w,
                            lens=lens,
                            schedule=schedule,
                            variant=variant,
                            rank=rank,
                            readouts=budget,
                            cached=condition["cached"],
                            sources=json.dumps(item["sources"]),
                        )
                    )
        seen.add((case["task"], case["item"]))
    assert len(seen) == count
table = pd.DataFrame(records)
assert (
    table[["model", "task", "item", "target", "lens", "schedule", "variant"]]
    .duplicated()
    .sum()
    == 0
)
assert table.query("variant=='v3' and schedule=='spread' and lens=='jpp'").groupby(
    "model"
).size().to_dict() == {"olmo": 286, "qwen": 526}


def save(frame, name):
    tmp = RESULTS / f".{name}.{os.getpid()}.tmp"
    frame.to_csv(tmp, index=False)
    tmp.replace(RESULTS / name)


save(table, "target-ranks.csv")
out = []
for (model, lens, schedule, variant), group in table.groupby(
    ["model", "lens", "schedule", "variant"]
):
    for k in (5, 10, 20):
        hit = group.assign(hit=group["rank"].le(k))
        scores = hit.groupby(["task", "item"]).hit.mean().groupby("task").mean()
        scores.loc["macro"] = scores.mean()
        for task, score in scores.items():
            subset = hit if task == "macro" else hit[hit.task == task]
            out.append(
                dict(
                    model=model,
                    lens=lens,
                    schedule=schedule,
                    variant=variant,
                    task=task,
                    cutoff=k,
                    recall_pct=100 * score,
                    hits=int(subset.hit.sum()),
                    targets=len(subset),
                    prompts=len(subset[["task", "item"]].drop_duplicates()),
                    median_readouts_per_target=subset.readouts.median(),
                )
            )
summary = pd.DataFrame(out)
save(summary, "scores.csv")
print(summary.query("task=='macro' and cutoff==10").to_string(index=False))
