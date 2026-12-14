"""Audit frozen single-list outputs and compute separate multi-readout diagnostics."""

import argparse
import json
from hashlib import sha256

import numpy as np
import pandas as pd
from learn import FAMILY_ORDER, OLD, OUT, ROOT, TOKENIZER
from lens_evals.eval_utils import candidate_token_ids
from sweep_profiles import evidence_files


def read_refs():
    refs = json.loads((OLD / "reference-labels.json").read_text())
    return {cohort: refs[cohort] for cohort in ("released", "fresh")}


def reduced_sweep(profile):
    rows = []
    for cohort, prompts in read_refs().items():
        for prompt in prompts:
            uid = prompt["uid"]
            targets = {
                word: forms
                for word in prompt["intermediates"]
                if (forms := candidate_token_ids(TOKENIZER, word))
            }
            best = {word: 21 for word in targets}
            for path, families in evidence_files(OUT, profile, uid):
                with np.load(path) as data:
                    assert data["uid"].item() == uid
                    names = data["families"].tolist()
                    ranks = data["best"][[names.index(name) for name in families]].min(
                        0
                    )
                    ids = data["ids"]
                for word, forms in targets.items():
                    rank = ranks[np.isin(ids, list(forms))].min(initial=21)
                    best[word] = min(best[word], int(rank))
            for word, rank in best.items():
                rows.append(
                    dict(
                        cohort=cohort,
                        task=prompt["task"],
                        item=prompt["item"],
                        uid=uid,
                        target=word,
                        **{profile: rank},
                    )
                )
    ranks = pd.DataFrame(rows)
    assert ranks.groupby("cohort").size().to_dict() == {"fresh": 96, "released": 526}
    summary = scores(ranks)
    ranks.to_csv(OUT / f"{profile}-sweep-ranks.csv", index=False)
    summary.to_csv(OUT / f"{profile}-sweep-scores.csv", index=False)
    print(summary.query("task == 'macro' and cutoff == 10").to_string(index=False))


def single_ranks(predicted, refs):
    assert set(predicted) == {r["uid"] for part in refs.values() for r in part}
    result = []
    for cohort, part in refs.items():
        for r in part:
            p = predicted[r["uid"]]
            assert all(len(lst) == len(set(lst)) == 20 for lst in p.values())
            labels = {
                w: s
                for w in r["intermediates"]
                if (s := candidate_token_ids(TOKENIZER, w))
            }
            for word, ids in labels.items():
                row = dict(
                    cohort=cohort,
                    task=r["task"],
                    item=r["item"],
                    uid=r["uid"],
                    target=word,
                )
                for method, lst in p.items():
                    row[method] = next(
                        (i for i, v in enumerate(lst, 1) if v in ids), 21
                    )
                result.append(row)
    return pd.DataFrame(result)


def oracle_ranks(refs):
    path = ROOT / "outputs/All-nonadjacent-J++/ten-points/target-ranks.csv"
    history = (
        pd.read_csv(path, keep_default_na=False)
        .query("model=='qwen'")
        .set_index(["task", "item", "intermediate"])
    )
    rows = []
    for cohort, part in refs.items():
        for r in part:
            with np.load(OUT / "evidence" / (r["uid"] + ".npz")) as z:
                ids = z["ids"]
                best = z["best"]
                names = list(z["families"])
            assert names == FAMILY_ORDER
            for w in r["intermediates"]:
                variants = candidate_token_ids(TOKENIZER, w)
                if not variants:
                    continue
                keep = np.isin(ids, list(variants))
                ranks = best[:, keep].min(1) if keep.any() else np.full(len(names), 65)
                scores = dict(zip(names, np.minimum(ranks, 21).astype(int)))
                scores["all_same"] = min(
                    scores[n] for n in ("real", "k2", "k3", "k4", "k8")
                )
                scores["uncentered_all"] = min(
                    scores[n] for n in names if n not in ("center4", "contrast4")
                )
                scores["all_views"] = min(scores.values())
                cumulative = min(scores["real"], scores["other_real"])
                for k in (2, 3, 4, 8):
                    scores[f"real_plus_{k}_same"] = min(scores["real"], scores[f"k{k}"])
                    scores[f"real_plus_{k}_cross"] = min(
                        scores["real"], scores[f"cross{k}"]
                    )
                    cumulative = min(cumulative, scores[f"k{k}"], scores[f"cross{k}"])
                    scores[f"through_{k}"] = cumulative
                scores["retrieval_ceiling"] = 1 if ranks.min() <= 64 else 21
                if cohort == "released":
                    old = int(history.loc[(r["task"], r["item"], w), "ten"])
                    scores["archived_pairs"] = old
                    scores["archived_plus_new"] = min(old, scores["all_views"])
                rows.append(
                    dict(
                        cohort=cohort,
                        task=r["task"],
                        item=r["item"],
                        uid=r["uid"],
                        target=w,
                        **scores,
                    )
                )
    return pd.DataFrame(rows)


def scores(frame):
    columns = ["cohort", "task", "uid", "item", "target"]
    rows = []
    for cohort, sub in frame.groupby("cohort"):
        data = sub.set_index(columns).dropna(axis=1, how="all")
        for k in (5, 10, 20):
            hit = data.le(k)
            task = (
                hit.groupby(level=["task", "uid"]).mean().groupby(level="task").mean()
            )
            task.loc["macro"] = task.mean()
            for t, values in task.iterrows():
                h = hit if t == "macro" else hit.xs(t, level="task")
                for method, v in values.items():
                    rows.append(
                        dict(
                            cohort=cohort,
                            task=t,
                            cutoff=k,
                            method=method,
                            recall_pct=100 * v,
                            hits=int(h[method].sum()),
                            targets=len(h),
                        )
                    )
    return pd.DataFrame(rows)


def paired(frame, comparisons):
    records = []
    for cohort, sub in frame.groupby("cohort"):
        index = ["task", "uid"]
        tasknames = sorted(sub.task.unique())
        rng = np.random.default_rng(0)
        weights = {}
        for t in tasknames:
            n = sub[sub.task == t].uid.nunique()
            weights[t] = rng.multinomial(n, np.full(n, 1 / n), size=20000) / n
        for k in (5, 10, 20):
            hit = sub.set_index(index)[
                sorted({v for pair in comparisons for v in pair})
            ].le(k)
            means = hit.groupby(level=index).mean()
            for a, b in comparisons:
                delta = means[b] - means[a]
                draws = 100 * np.mean(
                    [weights[t] @ delta.loc[t].to_numpy() for t in tasknames], axis=0
                )
                lo, hi = np.quantile(draws, [0.025, 0.975])
                records.append(
                    dict(
                        cohort=cohort,
                        cutoff=k,
                        before=a,
                        after=b,
                        delta_pp=100 * delta.groupby(level="task").mean().mean(),
                        lo=lo,
                        hi=hi,
                        gained=int((hit[b] & ~hit[a]).sum()),
                        lost=int((hit[a] & ~hit[b]).sum()),
                    )
                )
    return pd.DataFrame(records)


def main(step, *, full=False):
    if step == "oracle" and not full:
        return reduced_sweep("row4")
    refs = read_refs()
    if step == "oracle":
        rank = oracle_ranks(refs)
        name = "sweep"
    else:
        source = (
            OUT
            / {
                "direct": "learned-predictions.json",
                "reader": "predictions.json",
                "hybrid": "hybrid-predictions.json",
            }[step]
        )
        payload = source.read_bytes()
        p = json.loads(payload)
        old = json.loads((OLD / "predictions.json").read_text())["top20"]
        for uid in p:
            for key in ("prompt_pair", "prompt_layer", "fixed_layer"):
                p[uid]["earlier_" + key] = old[uid][key]
        if step == "hybrid":
            previous = json.loads((OUT / "predictions.json").read_text())
            selected = json.loads((OUT / "selection.json").read_text())["winner"]
            for uid in p:
                p[uid]["hidden_selected"] = previous[uid][selected]
        rank = single_ranks(p, refs)
        name = step
        if step == "direct":
            comp = [
                ("earlier_prompt_pair", "cross_routed_4"),
                ("same_routed_4", "cross_routed_4"),
                ("cross_routed_1", "cross_routed_4"),
            ]
        elif step == "hybrid":
            winner = json.loads((OUT / "hybrid-selection.json").read_text())["winner"]
            comp = [("earlier_prompt_pair", winner), ("hidden_selected", winner)]
        else:
            winner = json.loads((OUT / "selection.json").read_text())["winner"]
            comp = [
                ("earlier_prompt_pair", winner),
                ("earlier_prompt_layer", winner),
                ("real_aliases", winner),
                ("real_raw", winner),
            ]
        paired(rank, comp).to_csv(OUT / (name + "-paired.csv"), index=False)
        print("Scored SHA-256", sha256(payload).hexdigest())
    assert (
        rank.groupby("cohort").size().to_dict() == {"fresh": 96, "released": 526}
        and not rank.duplicated(["uid", "target"]).any()
    )
    agg = scores(rank)
    agg.to_csv(OUT / (name + "-scores.csv"), index=False)
    rank.to_csv(OUT / (name + "-ranks.csv"), index=False)
    print(
        agg.query("task=='macro' and cutoff==10")
        .pivot(index="method", columns="cohort", values="recall_pct")
        .round(2)
        .to_string()
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=("oracle", "direct", "reader", "hybrid"))
    p.add_argument(
        "--full",
        action="store_true",
        help="reproduce the original unpruned oracle sweep",
    )
    args = p.parse_args()
    main(args.step, full=args.full)
