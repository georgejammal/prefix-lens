"""Measure the size and prompt specificity of the union of the top-ten lists."""

import json
from functools import lru_cache

import numpy as np
import pandas as pd
from learn import OUT, TOKENIZER
from lens_evals.eval_utils import candidate_token_ids
from report import read_refs


@lru_cache(None)
def forms(target):
    return frozenset(candidate_token_ids(TOKENIZER, target))


def main():
    predictions = json.loads((OUT / "hybrid-predictions.json").read_text())
    method = json.loads((OUT / "hybrid-selection.json").read_text())["winner"]
    sizes, controls = [], []
    prefix_ready = (OUT / "prefix-sweep-ranks.csv").exists()
    if prefix_ready:
        chosen = json.loads((OUT / "prefix-selection.json").read_text())["winner"]
        prefix_predictions = json.loads((OUT / "prefix-predictions.json").read_text())
    for cohort, group in read_refs().items():
        pools = {}
        for r in group:
            uid = r["uid"]
            with np.load(OUT / "evidence" / f"{uid}.npz") as z:
                ids, ranks = z["ids"], z["best"]
                real = set(ids[ranks[list(z["families"]).index("real")] <= 10].tolist())
                sweep = set(ids[ranks.min(axis=0) <= 10].tolist())
            hybrid = set(predictions[uid][method][:10])
            pools[uid] = {
                "hybrid": hybrid,
                "real": real,
                "all_views": sweep,
                "all_views_plus_hybrid": sweep | hybrid,
            }
            if prefix_ready:
                with np.load(OUT / "prefix-evidence" / f"{uid}.npz") as z:
                    earlier = set(z["ids"][z["best"].min(axis=0) <= 10].tolist())
                new_single = set(prefix_predictions[uid][chosen][:10])
                pools[uid]["prefix_selected_single"] = new_single
                pools[uid]["new_views_plus_prefix_and_selected"] = (
                    sweep | earlier | new_single
                )
                pools[uid]["new_views_plus_prefix"] = sweep | earlier
                pools[uid]["new_views_plus_prefix_and_hybrid"] = (
                    sweep | earlier | hybrid
                )
            sizes.append(
                dict(
                    cohort=cohort,
                    task=r["task"],
                    uid=uid,
                    **{k: len(v) for k, v in pools[uid].items()},
                )
            )
        for r in group:
            uid = r["uid"]
            targets = [forms(w) for w in r["intermediates"] if forms(w)]
            others = [
                p["uid"] for p in group if p["task"] == r["task"] and p["uid"] != uid
            ]
            for name, pool in pools[uid].items():
                matched = sum(not pool.isdisjoint(w) for w in targets) / len(targets)
                mismatched = sum(
                    not pools[o][name].isdisjoint(w) for o in others for w in targets
                )
                controls.append(
                    {
                        "cohort": cohort,
                        "task": r["task"],
                        "uid": uid,
                        "method": name,
                        "matched": matched,
                        "other_prompt": mismatched / (len(others) * len(targets)),
                    }
                )
    pd.DataFrame(sizes).to_csv(OUT / "distinct-top10-token-counts.csv", index=False)
    task = (
        pd.DataFrame(controls)
        .groupby(["cohort", "task", "method"])[["matched", "other_prompt"]]
        .mean()
    )
    macro = task.groupby(["cohort", "method"]).mean().reset_index().assign(task="macro")
    result = pd.concat([task.reset_index(), macro], ignore_index=True)
    result[["matched", "other_prompt"]] *= 100
    result.to_csv(OUT / "matched-vs-other-prompt.csv", index=False)
    print(result.query("task == 'macro'").round(2).to_string(index=False))


if __name__ == "__main__":
    main()
