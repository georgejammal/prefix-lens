"""A second unseen-noun cohort. Fix before the semantic prior is run."""

from make_sentence import NOUNS, VERBS
from make_unseen import EXTRA
from itertools import combinations
from pathlib import Path
import json, random, re

NEW = {
    "ant": "is a tiny insect that carries crumbs back to a colony",
    "bat": "is a flying mammal that hangs upside down in a cave",
    "goat": "has a beard, climbs rocky hills and eats almost anything",
    "shark": "is a large predatory fish with a triangular fin and rows of sharp teeth",
    "crab": "walks sideways on the beach and has two pincers",
    "fox": "is a sly red canine with a bushy tail",
    "eagle": "is a majestic bird of prey with a hooked beak and powerful talons",
    "penguin": "is a flightless black and white bird that waddles on the ice",
    "zebra": "is an African equine with black and white stripes",
    "panda": "is a black and white bear that lives on bamboo in China",
    "deer": "is a woodland grazer with branching antlers",
    "giraffe": "is a spotted African mammal with an extremely long neck",
}


def make():
    assert not (set(NOUNS) | set(EXTRA)) & set(NEW)
    rng = random.Random(534)
    out = []
    for i, (x, y) in enumerate(combinations(NEW, 2)):
        for offset in (1, 4):
            verb = list(VERBS)[(i + offset) % 6]
            a, b = rng.sample([x, y], 2)
            key = f"reserve-{i}-{verb}"
            frame = f"In this fable, the first animal {NEW[a]}. The second animal {NEW[b]}. "
            for k in range(2):
                one, two = ("first", "second") if not k else ("second", "first")
                s, o = (a, b) if not k else (b, a)
                prompt = frame + f"The {one} will {VERBS[verb][0]} the {two}."
                assert all(
                    not re.search(r"\b" + w + r"\b", prompt.lower())
                    for w in (a, b, verb)
                )
                out.append(
                    dict(
                        id=f"{key}-{k}",
                        pair=key,
                        split="reserve",
                        group=f"{x}-{y}",
                        roles=[s, verb, o],
                        prompt=prompt,
                        target=f"The {s} will {verb} the {o}.",
                    )
                )
    assert len(out) == 264
    return out


if __name__ == "__main__":
    (Path(__file__).parent / "srcdata" / "reserve.json").write_text(
        json.dumps(make(), indent=1) + "\n"
    )
