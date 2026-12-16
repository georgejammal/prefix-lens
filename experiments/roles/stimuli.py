"""A balanced factorial design. Country names are evaluation annotations only."""

import json, itertools, random, re
from pathlib import Path

PAIRS = {
    "dev": dict(
        France="Paris",
        Italy="Rome",
        Germany="Berlin",
        Spain="Madrid",
        Russia="Moscow",
        Poland="Warsaw",
        Sweden="Stockholm",
        Greece="Athens",
    ),
    "test": dict(
        Brazil="São Paulo",
        Mexico="Guadalajara",
        Japan="Tokyo",
        China="Beijing",
        Canada="Toronto",
        Argentina="Buenos Aires",
        Australia="Sydney",
        Ireland="Dublin",
        Egypt="Cairo",
        Thailand="Bangkok",
        Chile="Santiago",
        Portugal="Lisbon",
    ),
}
ACTIONS = {
    "dev": [
        ("help", "helped", "offering help", "receiving help"),
        ("teach", "taught", "giving the lesson", "receiving the lesson"),
    ],
    "test": [
        (
            "fund",
            "funded",
            "providing financial support",
            "receiving financial support",
        ),
        ("host", "hosted", "welcoming guests", "visiting as guests"),
    ],
}


def generate():
    rows = []
    for phase, pool in PAIRS.items():
        pairs = list(itertools.combinations(pool, 2))
        verbs = [i % 2 for i in range(len(pairs))]
        random.Random(611021).shuffle(verbs)
        for k, (a, b) in enumerate(pairs):
            verb, pp, actor, recipient = ACTIONS[phase][verbs[k]]
            for order, voice, rev in itertools.product(
                [0, 1], ["active", "passive"], [0, 1]
            ):
                names = [a, b][:: 1 - 2 * order]
                cities = [pool[u] for u in names]
                x, y = ["first", "second"][:: 1 - 2 * rev]
                intro = f"In a fictional exchange, the first delegation comes from {cities[0]}. The second comes from {cities[1]}."
                clause = (
                    f"The {x} will {verb} the {y}."
                    if voice == "active"
                    else f"The {y} will be {pp} by the {x}."
                )
                event = intro + " " + clause
                questions = [
                    " The home country of the delegation " + q + " is"
                    for q in [actor, recipient]
                ]
                assert all(
                    not re.search(r"\b" + u + r"\b", event + "".join(questions), re.I)
                    for u in names
                )
                rows.append(
                    dict(
                        id=len(rows),
                        phase=phase,
                        pair=a + "-" + b,
                        order=order,
                        voice=voice,
                        rev=rev,
                        verb=verb,
                        cities=cities,
                        names=names,
                        event=event,
                        questions=questions,
                    )
                )
    assert len({r["event"] for r in rows}) == len(rows) == 752
    return rows


if __name__ == "__main__":
    Path(__file__).with_name("prompts.json").write_text(
        json.dumps(generate(), indent=1, ensure_ascii=False) + "\n"
    )
