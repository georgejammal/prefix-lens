"""Split the country errors into recovery, choosing a name and ordering failures."""

from analysis import S, read, OUT, save_csv
from country_gate import retell
from collections import defaultdict, Counter
import hashlib


def guesses(p):
    noun = {
        "reverse": False,
        "subject10": p["first"],
        "object10": p["second"],
        "words": ["", "", ""],
    }
    return {
        "raw": [p["first"][0], p["second"][0]],
        "filtered": retell(noun)[::2],
        "closed": p["closed"],
    }


def surface(row):
    return int(row["id"][-1])


def process(folder, m, trial, summary, roles):
    cases = read(S / "voice.json")
    assert (
        read(folder / "done.json")["test"]
        == hashlib.sha256((S / "voice.json").read_bytes()).hexdigest()
    )
    for method in ["J++", "Prefix", "final", "text"]:
        blob = read(folder / (method + ".json"))
        for training, pred in (blob if method == "text" else blob["verbs"]).items():
            for split in ["active", "passive", "paraphrase"]:
                batch = [(i, r) for i, r in enumerate(cases) if r["split"] == split]
                assert len(batch) == 264 and len(pred) == len(cases)
                order = [pred[i][0] == bool(surface(r)) for i, r in batch]
                action = [pred[i][1] == r["roles"][1] for i, r in batch]
                roles.append(
                    dict(
                        model=m,
                        method=method,
                        training=training,
                        split=split,
                        n=len(batch),
                        direction=sum(order),
                        action=sum(action),
                        both=sum(a and b for a, b in zip(order, action)),
                    )
                )
            if method == "text":
                continue
            for geometry, slot in blob["slots"].items():
                group = defaultdict(list)
                for r, p, (rev, verb) in zip(cases, slot, pred, strict=True):
                    assert r["id"] == p["id"]
                    for selector, (a, b) in guesses(p).items():
                        first, second = (b, a) if rev else (a, b)
                        predicted = [first, verb, second]
                        expected = [w.lower() for w in r["roles"]]
                        clue_order = expected[:: 1 - 2 * surface(r)]
                        hit = predicted == expected
                        obs = dict(
                            model=m,
                            method=method,
                            training=training,
                            geometry=geometry,
                            selector=selector,
                            split=r["split"],
                            item=r["id"],
                            pair=r["pair"],
                            group=r["group"],
                            decoded="{} will {} {}.".format(
                                (first or "[missing]").title(),
                                verb,
                                (second or "[missing]").title(),
                            ),
                            gold=r["target"],
                            hit=int(hit),
                            swapped=int(predicted == expected[::-1]),
                            complete=int(None not in predicted),
                            names=int([a, b] == clue_order[::2]),
                            direction=int(rev == bool(surface(r))),
                            verb=int(verb == expected[1]),
                        )
                        group[selector, r["split"]].append(obs)
                        trial.append(obs)
                for (sel, split), items in group.items():
                    pairs = defaultdict(list)
                    for r in items:
                        pairs[r["pair"]].append(r["hit"])
                    assert len(pairs) == 132 and all(
                        len(x) == 2 for x in pairs.values()
                    )
                    summary.append(
                        dict(
                            model=m,
                            method=method,
                            training=training,
                            geometry=geometry,
                            selector=sel,
                            split=split,
                            n=len(items),
                            pairs=len(pairs),
                            both=sum(all(x) for x in pairs.values()),
                            **{
                                k: sum(r[k] for r in items)
                                for k in (
                                    "hit",
                                    "swapped",
                                    "complete",
                                    "names",
                                    "direction",
                                    "verb",
                                )
                            },
                        )
                    )
    print("Voice", m, len(trial))


def errors():
    # Count one main cause per miss in a fixed order. The clue-stage checks
    # do not depend on action direction. They are compared to the annotation
    # only after prediction. Top-ten recall is an upper bound for the filter.
    cases = {
        r["id"]: r
        for f in ("delegations", "held")
        for r in read(S / (f + ".json"))
        if r["split"] != "train"
    }
    out = []
    for m in ["olmo", "qwen", "gemma"]:
        d = OUT / "implicit-v1-volta" / m / "delegations"
        if not (d / "metrics.json").exists():
            continue
        for method in ["J++", "Prefix", "final"]:
            groups = defaultdict(Counter)
            for p in read(d / (method + ".json")):
                r = cases[p["id"]]
                truth = [s.lower() for s in r["roles"]]
                rev = p["reverse"]
                a, verb, b = truth[:: 1 - 2 * surface(r)]
                l1, l2 = (
                    (p["object10"], p["subject10"])
                    if rev
                    else (p["subject10"], p["object10"])
                )
                x, _, y = retell(p)[:: -1 if rev else 1]
                c = groups[r["split"]]
                c["n"] += 1
                c["first_covered"] += int(a in l1)
                c["second_covered"] += int(b in l2)
                c["first_in_second"] += int(a in l2)
                c["correct_order"] += int(rev == bool(surface(r)))
                c["right_verb"] += int(verb == p["words"][1])
                c["both_names_covered"] += int(a in l1 and b in l2)
                if a not in l1 or b not in l2:
                    reason = "missing_name"
                elif x != a or y != b:
                    reason = "misranked"
                elif verb != p["words"][1]:
                    reason = "wrong_action"
                elif rev != bool(surface(r)):
                    reason = "wrong_direction"
                else:
                    reason = "exact"
                assert (reason == "exact") == (retell(p) == truth)
                c[reason] += 1
            for k, c in groups.items():
                out.append(
                    dict(
                        model=m,
                        method=method,
                        split=k,
                        **{
                            x: c[x]
                            for x in "n first_covered second_covered first_in_second correct_order right_verb both_names_covered missing_name misranked wrong_action wrong_direction exact".split()
                        },
                    )
                )
    save_csv("sentence_errors", out)


if __name__ == "__main__":
    trial, summary, roles = [], [], []
    for m in ["olmo", "qwen", "gemma"]:
        folder = OUT / "implicit-v1-volta" / m / "voice"
        if (folder / "done.json").exists():
            process(folder, m, trial, summary, roles)
    save_csv("voice_trials", trial)
    save_csv("voice", summary)
    save_csv("voice_roles", roles)
    errors()
