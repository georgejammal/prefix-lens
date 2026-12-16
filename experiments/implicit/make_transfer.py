"""Two locked evaluation sets for the factorized sentence reader.
Uses the same held-out animal combinations as the initial exploratory test,
with new clues, fresh action paraphrases and two distinct role cues.
"""

import re, random, json
from collections import Counter
from pathlib import Path

D = Path(__file__).parent / "srcdata"
clues = dict(
    dog="guards the house and growls at the postman",
    cat="catches mice and scratches the sofa",
    horse="pulls a carriage and wears iron shoes",
    cow="chews the cud and has an udder",
    duck="quacks and dives for weeds",
    rabbit="lives in a warren and has long ears",
    sheep="supplies wool and is tended by a shepherd",
    pig="has a curly tail and rolls in mud",
    lion="roars over its pride on the savanna",
    tiger="is a striped predator with orange fur",
    bear="is a grizzly with heavy paws",
    elephant="is the largest land mammal and has floppy ears",
)
actions = dict(
    help="come to the aid of",
    chase="sprint after",
    feed="bring dinner to",
    watch="monitor",
    teach="instruct",
    push="nudge",
)


def generate():
    source = json.loads((D / "sentences.json").read_text())
    rng = random.Random(9467)
    rows = []
    for x in source:
        if x["split"] != "new_wording" or not x["id"].endswith("-0"):
            continue
        n, v, m = x["roles"]
        a, b = rng.sample([n, m], 2)
        for split in ["fresh", "syntax"]:
            p = f"Two animals appear in a story. One {clues[a]}. The other {clues[b]}. "
            for k in (0, 1):
                actor, obj = (a, b) if k == 0 else (b, a)
                one, two = (
                    ("first", "second") if split == "fresh" else ("former", "latter")
                )
                if k:
                    one, two = two, one
                text = p + f"The {one} will {actions[v]} the {two}."
                assert not any(
                    re.search(r"\b" + w + r"\b", text.lower()) for w in [n, m, v]
                )
                pair = x["pair"].replace("new_wording", split)
                rows.append(
                    dict(
                        id=f"{pair}-{k}",
                        pair=pair,
                        group=x["group"],
                        split=split,
                        prompt=text,
                        roles=[actor, v, obj],
                        target=f"The {actor} will {v} the {obj}.",
                    )
                )
    assert len(set(x["prompt"] for x in rows)) == len(rows) == 720
    for x, y in zip(rows[::2], rows[1::2], strict=True):
        assert x["roles"] == y["roles"][::-1]
        assert Counter(re.findall(r"\w+", x["prompt"].lower())) == Counter(
            re.findall(r"\w+", y["prompt"].lower())
        )
    return rows


if __name__ == "__main__":
    rows = generate()
    (D / "transfer.json").write_text(json.dumps(rows, indent=1) + "\n")
    print(len(rows), rows[0]["prompt"])
