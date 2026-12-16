"""Country-level retellings. Only cities and verbs' paraphrases are visible."""

from pathlib import Path
import json, random, re
from itertools import combinations
from collections import Counter

SRC = Path(__file__).resolve().parent / "srcdata"
FIT = "France Italy Germany Spain Japan Brazil Sweden Portugal Russia Greece Poland Mexico".split()
TEST = "Argentina Australia Austria Chile Denmark Egypt Finland Hungary Ireland Norway Thailand Turkey".split()
CUES = {
    "fund": ["provide financial backing to", "cover the costs of"],
    "host": ["welcome as guests", "offer accommodation to"],
    "teach": ["give a lesson to", "offer instruction to"],
    "help": ["lend a hand to", "provide assistance to"],
}


# The template is a hypothetical event. It makes no claim about an actual government.
def build(locked=False):
    by_country = {}
    for r in json.loads((SRC / "hops.json").read_text()):
        if r["category"] == "language":
            by_country.setdefault(r["intermediate"], []).append(r)
    out = []
    rng = random.Random(514191 if locked else 72103)
    for split in (
        ["held_cities", "held_countries"]
        if locked
        else ["train", "cities", "countries", "syntax"]
    ):
        pool = FIT if split in ("train", "cities") else TEST
        if split == "held_countries":
            pool = "Colombia Cuba Iran Peru Romania Uruguay Venezuela Vietnam".split()
        city_index = int(split in ("cities", "held_cities"))
        for i, (x, y) in enumerate(combinations(pool, 2)):
            # All four verbs are possible for every country pair. Two sampled phrases
            # per pair with fresh randomization on each split.
            for verb in rng.sample(list(CUES), 2):
                a, b = rng.sample([x, y], 2)
                city, other = [by_country[k][city_index] for k in (a, b)]
                setup = f"In a fictional exchange, the first delegation comes from {city['city']}. The second comes from {other['city']}."
                key = f"{split}-{i}-{verb}"
                alt = int(split == "syntax")
                for reverse in [0, 1]:
                    one, two = (("former", "latter") if alt else ("first", "second"))[
                        :: 1 - 2 * reverse
                    ]
                    s, o = (a, b) if not reverse else (b, a)
                    tail = f" The {one} will {CUES[verb][alt]} the {two}."
                    if verb == "host" and not alt:
                        tail = f" The {one} will welcome the {two} as guests."
                    text = setup + tail
                    assert not any(
                        re.search(r"\b" + t.lower() + r"\b", text.lower())
                        for t in (s, o, verb)
                    )
                    out.append(
                        dict(
                            id=f"{key}-{reverse}",
                            pair=key,
                            split=split,
                            group=x + "-" + y,
                            roles=[s, verb, o],
                            city_a=city["city"],
                            city_b=other["city"],
                            prompt=text,
                            target=f"{s} will {verb} {o}.",
                        )
                    )
    assert len(out) == (376 if locked else 1056)
    assert len(set(r["prompt"] for r in out)) == len(out)
    for a, b in zip(out[::2], out[1::2], strict=True):
        assert a["roles"] == b["roles"][::-1] and Counter(
            re.findall(r"\w+", a["prompt"])
        ) == Counter(re.findall(r"\w+", b["prompt"]))
    return out


if __name__ == "__main__":
    for locked, f in [(False, "delegations"), (True, "held")]:
        (SRC / (f + ".json")).write_text(
            json.dumps(build(locked), indent=1, ensure_ascii=False) + "\n"
        )
