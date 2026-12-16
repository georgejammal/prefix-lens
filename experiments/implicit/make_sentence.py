"""Construct counterbalanced minimal pairs. The two texts have identical word counts.
Every test noun pair is absent in both orders throughout calibration.
"""

from pathlib import Path
from itertools import combinations
import json, random, re
from collections import Counter

NOUNS = {
    "dog": ["barks at passing cars", "wags its tail and fetches sticks"],
    "cat": ["purrs when stroked", "meows and uses a litter box"],
    "horse": ["neighs in the stable", "wears a saddle and gallops"],
    "cow": ["moos in the dairy barn", "has an udder and gives milk on a farm"],
    "duck": ["quacks on the pond", "has a flat bill and paddles with webbed feet"],
    "rabbit": ["hops around with long ears", "has a cotton tail and nibbles carrots"],
    "sheep": ["grows wool and bleats", "is shorn by a shepherd every spring"],
    "pig": ["oinks in the mud", "has a curly tail and a flat pink snout"],
    "lion": ["has a mane and roars", "is called the king of the jungle"],
    "tiger": [
        "has black stripes on orange fur",
        "is a large striped feline found in Bengal",
    ],
    "bear": [
        "hibernates in a den and loves honey",
        "catches salmon with big paws and sleeps through winter",
    ],
    "elephant": [
        "has tusks and a long trunk",
        "sprays water with its trunk and flaps its enormous ears",
    ],
}
VERBS = {
    "help": ["lend a hand to", "provide assistance to"],
    "chase": ["run in pursuit of", "race to catch"],
    "feed": ["give food to", "serve a meal to"],
    "watch": ["keep an eye on", "observe the movements of"],
    "teach": ["give a lesson to", "show a new skill to"],
    "push": ["shove", "use force to move"],
}


def generate():
    rng = random.Random(9331)
    rows = []
    for i, j in combinations(range(len(NOUNS)), 2):
        train = min(j - i, len(NOUNS) - j + i) <= 3
        a, b = list(NOUNS)[i], list(NOUNS)[j]
        for v, frames in VERBS.items():
            left, right = rng.sample([a, b], 2)
            for split in ["train"] if train else ["new_pairs", "new_wording"]:
                unseen = int(split == "new_wording")
                x, y = [NOUNS[w][unseen] for w in (left, right)]
                stem = f"In this fable, the first animal {x}. The second animal {y}. "
                if unseen:
                    stem = (
                        f"Two creatures meet. The first one {x}. The second one {y}. "
                    )
                pair = f"{split}-{i}-{j}-{v}"
                for direction in [0, 1]:
                    subj, obj = (left, right) if direction == 0 else (right, left)
                    one, two = (
                        ("first", "second") if direction == 0 else ("second", "first")
                    )
                    text = stem + f"The {one} will {frames[unseen]} the {two}."
                    assert all(
                        not re.search(r"\b" + w + r"\b", text.lower())
                        for w in (subj, v, obj)
                    )
                    rows.append(
                        dict(
                            id=pair + "-" + str(direction),
                            pair=pair,
                            group=f"{i}-{j}",
                            prompt=text,
                            split=split,
                            roles=[subj, v, obj],
                            target=f"The {subj} will {v} the {obj}.",
                        )
                    )
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        assert a["roles"] == b["roles"][::-1] and a["pair"] == b["pair"]
        assert Counter(re.findall(r"\w+", a["prompt"].lower())) == Counter(
            re.findall(r"\w+", b["prompt"].lower())
        )
    assert len({r["prompt"] for r in rows}) == len(rows)
    assert not {r["group"] for r in rows if r["split"] == "train"} & {
        r["group"] for r in rows if r["split"] != "train"
    }
    return rows


if __name__ == "__main__":
    rows = generate()
    print(Counter(r["split"] for r in rows))
    (Path(__file__).parent / "srcdata" / "sentences.json").write_text(
        json.dumps(rows, indent=1) + "\n"
    )
