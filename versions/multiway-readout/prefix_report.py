"""Score the full-prefix readers and reconstruct an exact diagnostic union."""

import json

import numpy as np
import pandas as pd
from learn import OUT, TOKENIZER
from lens_evals.eval_utils import candidate_token_ids
from report import paired, read_refs, reduced_sweep, scores, single_ranks


def diagnostic(*, full=False):
    if not full:
        return reduced_sweep("row5")
    refs = read_refs()
    previous = pd.read_csv(OUT / "sweep-ranks.csv", keep_default_na=False).set_index(
        ["uid", "target"]
    )
    rows = []
    for cohort, group in refs.items():
        for r in group:
            with np.load(OUT / "prefix-evidence" / (r["uid"] + ".npz")) as z:
                families = list(z["families"])
                ids = z["ids"]
                ranks = z["best"]
            for w in r["intermediates"]:
                forms = candidate_token_ids(TOKENIZER, w)
                if not forms:
                    continue
                use = np.isin(ids, forms)
                data = dict(
                    zip(
                        families,
                        ranks[:, use].min(1) if use.any() else [65] * len(families),
                    )
                )
                old = previous.loc[(r["uid"], w)]
                prior = int(
                    float(
                        old["archived_plus_new"]
                        if cohort == "released"
                        else old["all_views"]
                    )
                )
                p = min(data.values())
                data["all_prefix"] = p
                data["new_views_plus_prefix"] = min(int(old["all_views"]), p)
                data["prior_views"] = prior
                data["prior_plus_prefix_real"] = min(prior, data["prefix_real"])
                data["prior_plus_prefix_center_change"] = min(
                    data["prior_plus_prefix_real"],
                    data["prefix_center"],
                    data["prefix_change"],
                )
                data["prior_plus_all_prefix"] = min(prior, p)
                data["pool_ceiling"] = (
                    1 if int(old["retrieval_ceiling"]) == 1 or p <= 64 else 21
                )
                rows.append(
                    dict(
                        cohort=cohort,
                        task=r["task"],
                        item=r["item"],
                        uid=r["uid"],
                        target=w,
                        **{k: min(int(x), 21) for k, x in data.items()},
                    )
                )
    rank = pd.DataFrame(rows)
    assert rank.groupby("cohort").size().to_dict() == {"released": 526, "fresh": 96}
    rank.to_csv(OUT / "prefix-sweep-ranks.csv", index=False)
    s = scores(rank)
    s.to_csv(OUT / "prefix-sweep-scores.csv", index=False)
    print(
        s.query("task=='macro' and cutoff==10")
        .pivot(index="method", columns="cohort", values="recall_pct")
        .round(2)
    )


def readers():
    refs = read_refs()
    new = json.loads((OUT / "prefix-predictions.json").read_text())
    old = json.loads((OUT / "predictions.json").read_text())
    hybrid = json.loads((OUT / "hybrid-predictions.json").read_text())
    chosen = json.loads((OUT / "selection.json").read_text())["winner"]
    winner = json.loads((OUT / "hybrid-selection.json").read_text())["winner"]
    for uid in new:
        new[uid]["near_hidden"] = old[uid][chosen]
        new[uid]["near_hybrid"] = hybrid[uid][winner]
    rank = single_ranks(new, refs)
    rank.to_csv(OUT / "prefix-reader-ranks.csv", index=False)
    paired(
        rank, [("near_hidden", "prefix_hidden"), ("near_hybrid", "prefix_hybrid")]
    ).to_csv(OUT / "prefix-reader-paired.csv", index=False)
    s = scores(rank)
    s.to_csv(OUT / "prefix-reader-scores.csv", index=False)
    print(
        s.query("task=='macro'")
        .pivot(index=["cohort", "method"], columns="cutoff", values="recall_pct")
        .round(2)
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("step", choices=("diagnostic", "readers"))
    p.add_argument(
        "--full", action="store_true", help="reproduce the original unpruned diagnostic"
    )
    args = p.parse_args()
    if args.step == "diagnostic":
        diagnostic(full=args.full)
    else:
        readers()
