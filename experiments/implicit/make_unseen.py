"""New subject and object labels reserved for the vocabulary-level evaluation."""

from itertools import combinations
import random, json
from make_sentence import NOUNS, VERBS
from pathlib import Path

EXTRA = {
    "snake": "is a long legless reptile that hisses and sheds its skin",
    "frog": "starts life as a tadpole and croaks on a lily pad",
    "spider": "spins a web and has eight legs",
    "bee": "makes honey and lives in a hive",
    "whale": "is a huge marine mammal that breathes through a blowhole",
    "fish": "swims with fins and breathes through gills",
    "chicken": "lays eggs in a coop and clucks",
    "monkey": "swings from branch to branch and peels bananas",
    "mouse": "squeaks and nibbles cheese beside a tiny hole in the wall",
    "wolf": "howls at the full moon and hunts in a pack",
    "owl": "is a nocturnal bird that hoots and rotates its head",
    "camel": "crosses the desert with humps on its back",
}


def make():
    assert not set(EXTRA) & set(NOUNS)
    rng = random.Random(914)
    out = []
    for i, (x, y) in enumerate(combinations(EXTRA, 2)):
        for offset in (0, 3):
            verb = list(VERBS)[(i + offset) % 6]
            a, b = rng.sample([x, y], 2)
            key = f"novel-{i}-{verb}"
            frame = f"In this fable, the first animal {EXTRA[a]}. The second animal {EXTRA[b]}. "
            for k in range(2):
                one, two = ("first", "second") if not k else ("second", "first")
                s, o = (a, b) if not k else (b, a)
                prompt = frame + f"The {one} will {VERBS[verb][0]} the {two}."
                import re

                assert all(
                    not re.search(r"\b" + w + r"\b", prompt.lower())
                    for w in (a, b, verb)
                )
                out.append(
                    dict(
                        id=f"{key}-{k}",
                        pair=key,
                        split="novel",
                        group=f"{x}-{y}",
                        roles=[s, verb, o],
                        prompt=prompt,
                        target=f"The {s} will {verb} the {o}.",
                    )
                )
    assert len(out) == 264
    return out


if __name__ == "__main__":
    (Path(__file__).parent / "srcdata" / "novel.json").write_text(
        json.dumps(make(), indent=1) + "\n"
    )
