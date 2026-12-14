"""Join the existing J++ searches to the nested extra batches of readouts."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


OUT = Path(__file__).resolve().parents[2] / "outputs"
HERE = OUT / "Extended-prefix-Jpp"
FAMILIES = ("far2", "far3", "far4", "far8", "far_center4")
BATCH = 5120
MODELS = {"qwen": 329, "olmo": 227}


def make_manifest(model):
    if model == "qwen":
        root = OUT / "Qwen-multiway-readout"

        def table(filename):
            return (
                pd.read_csv(root / filename, keep_default_na=False)
                .query("cohort == 'released'")
                .set_index(["task", "item", "target"])
            )

        ranks = (
            table("union-ranks.csv")[["new_views_plus_prefix"]]
            .rename(columns={"new_views_plus_prefix": "full"})
            .join(table("row5-sweep-ranks.csv")[["row5"]])
        )
        previous = table("prefix-sweep-ranks.csv")[list(FAMILIES)].min(axis=1)
    else:
        root = OUT / "OLMo-multiway-readout"
        ranks = (
            pd.read_csv(root / "target-ranks.csv", keep_default_na=False)
            .set_index(["task", "item", "intermediate"])
            .rename(columns={"row5_full": "full"})
        )
    assert ranks.index.is_unique
    counters = pd.read_csv(
        OUT / "Logit-multiway-readout" / model / "readout-counts.csv"
    ).set_index("uid")
    result = []
    for i in range(MODELS[model]):
        with np.load(OUT / "Logit-multiway-readout" / model / f"{i:03d}.npz") as z:
            key = tuple(z["key"].tolist())
            uid, length, words = str(z["uid"]), int(z["length"]), z["targets"].tolist()
        if model == "olmo":
            with np.load(root / "prefix" / f"{i:03d}.npz") as p:
                assert (
                    tuple(p["key"].tolist()) == key and p["targets"].tolist() == words
                )
                old_far = np.minimum.reduce([p[k].min(0) for k in FAMILIES])
        else:
            old_far = [previous.loc[(*key, w)] for w in words]
        row = counters.loc[uid]
        assert (row["task"], row["item"]) == key
        info = dict(
            index=i,
            uid=uid,
            task=key[0],
            item=key[1],
            length=length,
            reduced_lists=int(row.row5),
            full_lists=int(row.row5) + 7168,
            row5={},
            full={},
            original_far={},
        )
        for w, rank in zip(words, old_far, strict=True):
            small, full = ranks.loc[(*key, w), ["row5", "full"]]
            assert (full <= 10 or small > 10) and (full <= 10 or rank > 10)
            info["row5"][w] = bool(small <= 10)
            info["full"][w] = bool(full <= 10)
            info["original_far"][w] = bool(rank <= 10)
        result.append(info)
    assert sum(len(r["full"]) for r in result) == len(ranks)
    (HERE / f"{model}.json").write_text(json.dumps(result, indent=1))


def summarize(here, manifests):
    results = []
    for model in MODELS:
        records = []
        for m in json.loads((manifests / f"{model}.json").read_text()):
            p = here / model / f"{m['index']:03d}.json"
            first = {w: 0 if hit else None for w, hit in m["full"].items()}
            if not all(m["full"].values()):
                data = json.loads(p.read_text())
                assert data["complete"] and data["uid"] == m["uid"]
                assert data["task"] == m["task"] and data["item"] == m["item"]
                assert first.keys() == data["first"].keys()
                for w, value in data["first"].items():
                    assert (value == 0) == m["full"][w]
                    assert value is None or 0 <= value <= 8
                first = data["first"]
            for w, first_batch in first.items():
                records.append(
                    dict(
                        task=m["task"],
                        item=m["item"],
                        target=w,
                        row5=m["row5"][w],
                        full=m["full"][w],
                        first_batch=first_batch,
                    )
                )
        table = pd.DataFrame(records)
        table.to_csv(here / f"{model}-targets.csv", index=False)
        for k in (0, 1, 2, 4, 8):
            hits = table.assign(hit=table.first_batch.le(k))
            by_item = hits.groupby(["task", "item"]).hit.mean()
            scores = by_item.groupby(level="task").mean()
            scores["macro"] = scores.mean()
            for task, score in scores.items():
                group = hits if task == "macro" else hits[hits.task.eq(task)]
                results.append(
                    dict(
                        model=model,
                        extra_lists=BATCH * k,
                        task=task,
                        recall10=100 * score,
                        targets=len(group),
                        hits=int(group.hit.sum()),
                    )
                )
    scores = pd.DataFrame(results)
    scores.to_csv(here / "scores.csv", index=False)
    print(scores.query("task == 'macro'").to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["prepare", "score"])
    p.add_argument("--output-dir", type=Path, default=HERE)
    p.add_argument("--manifest-dir", type=Path, default=HERE)
    args = p.parse_args()
    if args.stage == "prepare":
        for model in MODELS:
            make_manifest(model)
    else:
        summarize(args.output_dir, args.manifest_dir)
