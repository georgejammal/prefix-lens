"""Matched calibration pairs and disjoint controls. Each pair has the same final answer."""

import json, itertools, random, re, operator
from pathlib import Path

HERE = Path(__file__).resolve().parent


def nums(s):
    words = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
    return tuple(
        int(t) if t.isdigit() else words.index(t)
        for t in re.findall(r"\d+|[a-z]+", s.lower().split(".")[-1])
        if t.isdigit() or t in words
    )


def construct():
    used = set()
    for split in ("fit", "official", "contrast"):
        cases = json.loads(
            (HERE.parent / "arith-route-v1" / f"{split}.json").read_text()
        )
        used.update(nums(c["prompt"]) for c in cases)
    rng = random.Random(712034)
    rows = {"same_fit": [], "same_test": []}

    def pair(key, task, p, q, x, y, ans):
        i = len(rows[key]) // 2
        assert x != y and ans not in (x, y)
        for arm, (prompt, gold, bad) in enumerate([(p, x, y), (q, y, x)]):
            rows[key].append(
                dict(
                    name=f"{key}-{i}-{arm}",
                    task=task,
                    prompt=prompt,
                    gold=str(gold),
                    foil=str(bad),
                    answer=str(ans),
                    pair=i,
                )
            )

    for sym, op in [("+", operator.add), ("*", operator.mul)]:
        triples = list(itertools.product(range(2, 15), range(2, 10), range(2, 15)))
        rng.shuffle(triples)
        n = 0
        for a, b, c in triples:
            x, y = op(a, b), op(b, c)
            ans = op(x, c)
            if (a, b, c) in used or x == y or {x, y} & {a, b, c} or ans > 999:
                continue
            used.add((a, b, c))
            used.add((c, b, a))
            assert ans == op(a, y)
            pair(
                "same_fit" if n < 48 else "same_test",
                "arithmetic",
                f"({a} {sym} {b}) {sym} {c} = ",
                f"{a} {sym} ({b} {sym} {c}) = ",
                x,
                y,
                ans,
            )
            n += 1
            if n == 68:
                break
        assert n == 68
    # Within-continent city pairs. No test cities recur in calibration.
    groups = {
        "Europe": [
            ("Paris", "France"),
            ("Berlin", "Germany"),
            ("Madrid", "Spain"),
            ("Rome", "Italy"),
            ("Lisbon", "Portugal"),
            ("Vienna", "Austria"),
            ("Warsaw", "Poland"),
            ("Athens", "Greece"),
            ("Dublin", "Ireland"),
            ("Oslo", "Norway"),
            ("Brussels", "Belgium"),
            ("Amsterdam", "Netherlands"),
        ],
        "Asia": [
            ("Tokyo", "Japan"),
            ("Beijing", "China"),
            ("Bangkok", "Thailand"),
            ("Mumbai", "India"),
            ("Hanoi", "Vietnam"),
            ("Jakarta", "Indonesia"),
            ("Tehran", "Iran"),
            ("Baghdad", "Iraq"),
            ("Karachi", "Pakistan"),
            ("Manila", "Philippines"),
        ],
        "Africa": [
            ("Cairo", "Egypt"),
            ("Nairobi", "Kenya"),
            ("Lagos", "Nigeria"),
            ("Casablanca", "Morocco"),
            ("Accra", "Ghana"),
            ("Addis Ababa", "Ethiopia"),
        ],
        "South America": [
            ("Rio de Janeiro", "Brazil"),
            ("Buenos Aires", "Argentina"),
            ("Lima", "Peru"),
            ("Santiago", "Chile"),
            ("Bogotá", "Colombia"),
            ("Caracas", "Venezuela"),
        ],
    }
    templates = [
        "Fact: The continent containing the country where {} is located is",
        "The country in which {} lies is on the continent of",
        "Geography quiz. The country that contains {} belongs to the continent of",
        "The country where the city of {} is found is part of the continent of",
    ]
    for continent, cities in groups.items():
        for i in range(0, len(cities), 2):
            (x, a), (y, b) = cities[i : i + 2]
            for form in templates[: 2 if i + 2 == len(cities) else 4]:
                pair(
                    "same_test" if i + 2 == len(cities) else "same_fit",
                    "geography",
                    form.format(x),
                    form.format(y),
                    a,
                    b,
                    continent,
                )
    for k, v in rows.items():
        assert len({r["prompt"] for r in v}) == len(v)
        print(k, len(v))
    assert not {r["prompt"] for r in rows["same_fit"]} & {
        r["prompt"] for r in rows["same_test"]
    }
    return rows


if __name__ == "__main__":
    (HERE / "same.json").write_text(
        json.dumps(construct(), indent=1, ensure_ascii=False)
    )
