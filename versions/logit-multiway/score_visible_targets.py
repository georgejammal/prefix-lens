"""Rescore rows 4 and 5 after removing prompts with a literal target exposure."""

import csv
import json
from pathlib import Path

import numpy as np


OUT = Path(__file__).resolve().parents[2] / "outputs"
AUDIT = OUT / "Visible-target-audit"
TASKS = ("association", "poetry")


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (AUDIT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def ranks_by_item():
    table = {}
    for model in ("qwen", "olmo"):
        for lens in ("Logit", "J++"):
            for method in ("row4", "row5"):
                if lens == "Logit":
                    source = OUT / "Logit-multiway-readout" / model / "target-ranks.csv"
                elif model == "olmo":
                    source = OUT / "OLMo-multiway-readout/target-ranks.csv"
                else:
                    source = OUT / "Qwen-multiway-readout" / f"{method}-sweep-ranks.csv"
                for r in read(source):
                    if (
                        r["task"] not in TASKS
                        or r.get("cohort", "released") != "released"
                    ):
                        continue
                    key = (
                        model,
                        r["task"],
                        r["item"],
                        r.get("intermediate", r.get("target")),
                    )
                    column = f"{lens}_{method}"
                    values = table.setdefault(key, {})
                    assert column not in values
                    values[column] = int(r[method])
    return table


def main():
    ranks = ranks_by_item()
    items = []
    for p in json.loads((AUDIT / "prefixes.json").read_text()):
        model, task, item, target = key = tuple(
            p[k] for k in ("model", "task", "item", "target")
        )
        ix = p["cache_index"]
        with np.load(OUT / "Logit-multiway-readout" / model / f"{ix:03d}.npz") as cache:
            assert cache["targets"].tolist() == [target] and cache["key"].tolist() == [
                task,
                item,
            ]
            assert cache["uid"].item() == p["uid"] and int(cache["length"]) == len(
                p["visible_ids"]
            )
        accepted = set(p["accepted_ids"])
        matches = [i for i, tok in enumerate(p["visible_ids"]) if tok in accepted]
        assert p["token_match_positions"] == matches
        token_seen, word_seen = bool(matches), bool(p["word_match_spans"])
        rr = ranks.pop(key)
        assert len(rr) == 4
        items.append(
            dict(
                model=model,
                task=task,
                item=item,
                target=target,
                uid=p["uid"],
                token_seen=int(token_seen),
                word_seen=int(word_seen),
                copy_free=int(not (token_seen or word_seen)),
                match_positions=json.dumps(matches),
                readout_index=p["readout_index"],
                visible_text=p["visible_text"],
                **rr,
            )
        )
    assert not ranks
    summary = []
    for model in ("qwen", "olmo"):
        for task in TASKS:
            group = [r for r in items if (r["model"], r["task"]) == (model, task)]
            assert len({r["item"] for r in group}) == len(group)
            clean = [r for r in group if r["copy_free"]]
            for lens in ("Logit", "J++"):
                for method in ("row4", "row5"):
                    col = f"{lens}_{method}"
                    full_hits = sum(r[col] <= 10 for r in group)
                    clean_hits = sum(r[col] <= 10 for r in clean)
                    summary.append(
                        dict(
                            model=model,
                            task=task,
                            lens=lens,
                            method=method,
                            prompts=len(group),
                            token_seen=sum(r["token_seen"] for r in group),
                            word_seen=sum(r["word_seen"] for r in group),
                            copy_free=len(clean),
                            hits_all=full_hits,
                            hits_copy_free=clean_hits,
                            recall_all=100 * full_hits / len(group),
                            recall_copy_free=100 * clean_hits / len(clean),
                        )
                    )
    save("items.csv", items)
    save("recall10.csv", summary)
    for r in items:
        if not r["copy_free"]:
            print(r)
    for r in summary:
        print(
            r["model"],
            r["task"],
            r["lens"],
            r["method"],
            r["hits_all"],
            r["prompts"],
            r["hits_copy_free"],
            r["copy_free"],
        )


if __name__ == "__main__":
    main()
