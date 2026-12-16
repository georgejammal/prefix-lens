"""Regrade the open-noun reader and causal role tests from raw records."""

from analysis import OUT, S, read, get, save_csv, pct, boot
from collections import defaultdict
from statistics import mean, median
from roles import report


def words(folder):
    preds = []
    summary = []
    for name in ("novel", "lexical"):
        root = folder / name
        if not (root / "metrics.json").exists():
            continue
        data = read(root / "metrics.json")
        raw = read(S / "novel.json") + (
            [] if name == "novel" else read(S / "reserve.json")
        )
        assert len({r["id"] for r in raw}) == len(raw)
        for key, stats in data.items():
            p = read(root / (key + ".json"))["predictions"]
            verify = report(p, raw)
            for split, s in verify.items():
                info = stats if name == "novel" else stats[split]
                assert all(info[k] == v for k, v in s.items())
                a, b, c = [], [], []
                for row, r in zip(p, raw, strict=True):
                    assert row["id"] == r["id"] and row["words"][::2] == [
                        row["subject10"][0],
                        row["object10"][0],
                    ]
                    if r["split"] != split:
                        continue
                    subj, verb, obj = r["roles"]
                    correct = int(row["words"] == r["roles"])
                    cover = int(
                        subj in row["subject10"]
                        and obj in row["object10"]
                        and row["words"][1] == verb
                    )
                    a.append(correct)
                    b.append(cover)
                    c.append(r["group"])
                    preds.append(
                        dict(
                            stage=name,
                            arm=key,
                            split=split,
                            item=r["id"],
                            exact=correct,
                            both10=cover,
                            target=r["target"],
                            decoded="The %s will %s the %s." % tuple(row["words"]),
                            subject10=" ".join(row["subject10"]),
                            object10=" ".join(row["object10"]),
                        )
                    )
                assert sum(b) == info.get("top10", info.get("both10"))
                lo, hi = boot(a, c)
                summary.append(
                    dict(
                        stage=name,
                        arm=key,
                        split=split,
                        **s,
                        exact_pct=pct(a),
                        low=lo,
                        high=hi,
                        both10=sum(b),
                        both10_pct=pct(b),
                        eligible=info.get(
                            "eligible", info.get("single_token_eligible")
                        ),
                        role=info.get("role"),
                    )
                )
    return summary, preds


def role_effect(folder):
    raw = get(folder / "roleswap")
    if not raw:
        return [], []
    prompts = read(S / "roleswap.json")
    rows = []
    for result in raw:
        if "skip" in result:
            continue
        r = prompts[result["i"]]
        j = r["changed_role"]
        assert j == result["changed_role"]
        answers = result["answers"]

        # Always compare with the same unedited prediction batched with the intervention.
        def r1(k, role, index):
            return answers[k][role]["base"]["ranks"][index] == 1

        def unique(k, role, index, arm="base"):
            sets = answers[k][role][arm]["ranks"]
            return sets[index] == min(sets) and sets.count(sets[index]) == 1

        restricted = all(unique(k, j, k) and unique(k, 1 - j, 2) for k in (0, 1))
        for k in (0, 1):
            new = 1 - k
            both_changed = r1(k, j, k) and r1(new, j, new)
            clean = both_changed and r1(k, 1 - j, 2) and r1(new, 1 - j, 2)
            for arm in answers[k][j]:

                def delta(role):
                    cond = answers[k][role]

                    def margin(x):
                        return x["logmass"][new] - x["logmass"][k]

                    return margin(cond[arm]) - margin(cond["base"])

                gate = answers[k][j][arm]
                fixed = answers[k][1 - j][arm]
                changed = gate["ranks"][new] == 1
                preserved = fixed["ranks"][2] == 1
                rows.append(
                    dict(
                        item=result["i"],
                        direction=k,
                        role=("agent", "patient")[j],
                        verb=r["verb"],
                        arm=arm,
                        changed_clean=int(both_changed),
                        both_clean=int(clean),
                        changed=int(changed),
                        retained=int(preserved),
                        joint=int(changed and preserved),
                        restricted=int(restricted),
                        closed_joint=int(
                            unique(k, j, new, arm) and unique(k, 1 - j, 2, arm)
                        ),
                        new_vs_old=int(gate["ranks"][new] < gate["ranks"][k]),
                        delta=delta(j),
                        fixed_delta=delta(1 - j),
                        selectivity=delta(j) - delta(1 - j),
                    )
                )
    out = []
    for flag in ("all", "changed_clean", "both_clean", "restricted"):
        for role in ("all", "agent", "patient"):
            groups = defaultdict(list)
            for r in rows:
                if (flag == "all" or r[flag]) and (role == "all" or r["role"] == role):
                    groups[r["arm"]].append(r)
            for arm, vals in groups.items():
                count = lambda field: sum(x[field] for x in vals)
                med = lambda field: round(median(x[field] for x in vals), 4)
                avg = lambda field: round(mean(x[field] for x in vals), 4)
                lo, hi = boot([x["joint"] for x in vals], [x["item"] for x in vals])
                out.append(
                    dict(
                        subset=flag,
                        role=role,
                        method=arm,
                        n=len(vals),
                        changed=count("changed"),
                        retained=count("retained"),
                        joint=count("joint"),
                        closed_joint=count("closed_joint"),
                        new_vs_old=count("new_vs_old"),
                        joint_pct=pct([x["joint"] for x in vals]),
                        low=lo,
                        high=hi,
                        avg_changed=avg("delta"),
                        avg_fixed=avg("fixed_delta"),
                        avg_diff=avg("selectivity"),
                        median_changed=med("delta"),
                        median_fixed=med("fixed_delta"),
                        median_diff=med("selectivity"),
                    )
                )
    return out, rows


if __name__ == "__main__":
    data = defaultdict(list)
    for backend, suffix in [("native", ""), ("volta", "-volta")]:
        for model in ("olmo", "qwen", "gemma"):
            folder = OUT / ("implicit-v1" + suffix) / model
            for key, rows in zip(
                ["open_words", "decoded", "role_swap", "role_trials"],
                (*words(folder), *role_effect(folder)),
                strict=True,
            ):
                data[key].extend(dict(backend=backend, model=model, **r) for r in rows)
    for key, v in data.items():
        save_csv(key, v)
    print({k: len(v) for k, v in data.items()})
