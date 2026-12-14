from routing_stats import root, read
from review import save
import numpy as np
from collections import Counter


def main():
    dest = root / "transfer"
    prompts = read(root / "crossed" / "cases.json")["questions"]
    out = []
    sig = set()
    for n, c in prompts.items():
        d = read(dest / f"{n}.json")
        sig.add(d["signature"])
        assert len(d["rows"]) == 8
        for row in d["rows"]:
            target = row["target"]
            b = prompts[target]
            assert b["task"] == c["task"] and b["country"] != c["country"]
            scores = row["results"]
            for k, w in scores.items():
                out.append(
                    dict(
                        source=n,
                        destination=target,
                        question="language" if not c["task"] else "capital",
                        method=k,
                        clean_correct=c["rank"] == b["rank"] == 1,
                        replay_correct=scores["clean"]["old"]
                        == scores["all"]["new"]
                        == 1,
                        base=c["answer"],
                        counterfactual=b["answer"],
                        **w,
                        change=w["gap"] - scores["clean"]["gap"],
                    )
                )
    assert len(sig) == 1 and len(out) == 160 * 19
    save("olmo-transfer-details.csv", out)
    data = []
    for task in ["language", "capital"]:
        for cohort in ["all", "paired", "paired_and_replay"]:
            for scheme in [
                "clean",
                "all",
                "fixed",
                "omit",
                "attended",
                "values",
                "keys",
                "only_city",
                "without_city",
                "random",
            ]:
                samples = [
                    r
                    for r in out
                    if r["question"] == task
                    and (
                        r["method"].startswith("random_")
                        if scheme == "random"
                        else r["method"] == scheme
                    )
                    and (cohort == "all" or r["clean_correct"])
                    and (cohort != "paired_and_replay" or r["replay_correct"])
                ]
                if not samples:
                    continue
                hits = sum(r["new"] == 1 for r in samples)
                exact = sum(
                    r["argmax"].strip().lower() == r["counterfactual"].lower()
                    for r in samples
                )
                vals = np.array([r["change"] for r in samples])
                data.append(
                    dict(
                        question=task,
                        cohort=cohort,
                        method=scheme,
                        hits=hits,
                        tests=len(samples),
                        hit_percent=100 * hits / len(samples),
                        greedy=exact,
                        mean_change=vals.mean(),
                    )
                )
                if cohort == "paired":
                    print(
                        task, scheme, hits, len(samples), exact, round(vals.mean(), 2)
                    )
    save("olmo-transfer.csv", data)


if __name__ == "__main__":
    main()
