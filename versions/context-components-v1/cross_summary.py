from routing_stats import read, root
from review import save
import numpy as np
from collections import defaultdict


def main():
    path = root / "crossed"
    data = read(path / "cases.json")
    q = data["questions"]
    policies = data["policies"]
    save("olmo-city-questions.csv", [dict(key=k, **v) for k, v in q.items()])
    examples = []
    for key in q:
        f = read(path / (key + ".json"))
        assert f["signature"] == data["signature"] and len(f["results"]) == 8
        for r in f["results"]:
            assert min(r["checks"]) > 0.96
            tags = [r[k] for k in ["source", "place_donor", "task_donor", "target"]]
            assert len(set(tags)) == 4 and len({q[t]["answer"] for t in tags}) == 4
            cq = [q[t]["rank"] == 1 for t in tags]
            controls = [
                r[role][policies.index(policy)] == 1
                for role, policy in [("base", "eBB"), ("city", "eCC"), ("task", "eTT")]
            ]
            for j, p in enumerate(policies):
                examples.append(
                    dict(
                        source=key,
                        city_from=tags[1],
                        task_from=tags[2],
                        target=tags[3],
                        base_answer=q[key]["answer"],
                        city_answer=q[tags[1]]["answer"],
                        task_answer=q[tags[2]]["answer"],
                        target_answer=q[tags[3]]["answer"],
                        all_clean=all(cq),
                        all_controls=all(controls),
                        target_clean=cq[3],
                        policy=p,
                        word=r["word"][j],
                        hit=r["new"][j] == 1,
                        **{
                            k: r[k][j]
                            for k in [
                                "new",
                                "base",
                                "city",
                                "task",
                                "new_logit",
                                "base_logit",
                                "city_logit",
                                "task_logit",
                            ]
                        },
                    )
                )
    save("olmo-recombination.csv", examples)
    summary = []
    for cohort, fn in [
        ("all", lambda r: True),
        ("target_clean", lambda r: r["target_clean"]),
        ("all_clean", lambda r: r["all_clean"]),
        ("all_clean_and_controls", lambda r: r["all_clean"] and r["all_controls"]),
    ]:
        for p in policies:
            rows = [r for r in examples if r["policy"] == p and fn(r)]
            if not rows:
                continue
            n = len(rows)
            hits = sum(r["hit"] for r in rows)
            summary.append(
                dict(
                    cohort=cohort,
                    policy=p,
                    queries=p[0],
                    keys=p[1],
                    values=p[2],
                    n=n,
                    hits=hits,
                    rate=100 * hits / n,
                    exact=sum(
                        r["word"].strip().lower() == r["target_answer"].lower()
                        for r in rows
                    ),
                    base_first=sum(r["base"] == 1 for r in rows),
                    city_first=sum(r["city"] == 1 for r in rows),
                    task_first=sum(r["task"] == 1 for r in rows),
                    median_rank=np.median([r["new"] for r in rows]),
                )
            )
    for c in ["all", "all_clean"]:
        print(c)
        for v in (
            "eBB",
            "eCC",
            "eTT",
            "TCC",
            "TBB",
            "eBC",
            "eCB",
            "ePP",
            "ePS",
            "eSS",
            "ePC",
            "eCP",
            "eTC",
            "eCT",
            "TPP",
            "BPP",
            "CPP",
            "TTC",
            "TCT",
        ):
            print(
                v,
                [
                    (r["hits"], r["n"], r["exact"], r["median_rank"])
                    for r in summary
                    if r["cohort"] == c and r["policy"] == v
                ],
            )
    print([(k, v["rank"], v["word"]) for k, v in q.items() if v["rank"] != 1])
    save("olmo-recombination-summary.csv", summary)


if __name__ == "__main__":
    main()
