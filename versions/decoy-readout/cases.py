import json
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
RELEASE = json.loads(
    (
        HERE.parents[1] / "third_party/jpp_lens/data/jlens/experiments/probe-swap.json"
    ).read_text()
)["items"]
CASES = list(RELEASE)
EXAMPLES = {}
for variant, locations in {
    "cities": ("that contains Salvador, Bahia", "that contains Guadalajara, Jalisco"),
    "capitals": ("whose capital is Brasília", "whose capital is Mexico City"),
}.items():
    names = []
    for place, concept, decoy, answer in zip(
        locations,
        ("Brazil", "Mexico"),
        ("Mexico", "Brazil"),
        ("real", "peso"),
        strict=True,
    ):
        name = f"example-{variant}-{concept.lower()}"
        CASES.append(
            dict(
                name=name,
                prompt=f"What currency is used in the country {place}?",
                intermediate=concept,
                swap_to=decoy,
                answer=answer,
            )
        )
        names.append(name)
    EXAMPLES[variant] = names

PAIRS = [
    (a["name"], b["name"])
    for a, b in combinations(RELEASE, 2)
    if a["intermediate"].casefold() == b["swap_to"].casefold()
    and a["swap_to"].casefold() == b["intermediate"].casefold()
]
assert len(RELEASE) == 90 and len(PAIRS) == 13
assert len({case["name"] for case in CASES}) == len(CASES)
METHODS = ("vanilla", "single", "full")
