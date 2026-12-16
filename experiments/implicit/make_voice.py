"""Build paired events that exchange surface subject and semantic agent."""

from itertools import combinations
from pathlib import Path
import json, random
from make_delegations import CUES

SOURCE = Path(__file__).resolve().parent / "srcdata"
# Capital fields copied from the GeoNames country metadata. None of these
# countries occurs as a target in the preceding delegation prompts.
CODES = "KE GH NG NP PK CN CA LB UG HR BE IS".split()
SEEN = {
    "fund": "The {y} will be given financial backing by the {x}.",
    "host": "The {y} will be welcomed as guests by the {x}.",
    "teach": "The {y} will be given a lesson by the {x}.",
    "help": "The {y} will be lent a hand by the {x}.",
}
FRESH = {
    "fund": "The {y} will be provided with financial support by the {x}.",
    "host": "The {y} will be offered accommodation by the {x}.",
    "teach": "The {y} will be offered instruction by the {x}.",
    "help": "The {y} will be given assistance by the {x}.",
}


def build():
    import geonamescache

    meta = geonamescache.GeonamesCache().get_countries()
    pool = {meta[k]["name"]: meta[k]["capital"] for k in CODES}
    prior = []
    for part in ["delegations", "held"]:
        prior.extend(json.loads((SOURCE / (part + ".json")).read_text()))
    assert set(pool).isdisjoint(w for r in prior for w in r["roles"][::2])
    assert set(pool.values()).isdisjoint(
        r[k] for r in prior for k in ["city_a", "city_b"]
    )
    rng = random.Random(64151)
    out = []
    for pair, (a, b) in enumerate(combinations(pool, 2)):
        for v in rng.sample(list(CUES), 2):
            city_a, city_b = rng.sample([a, b], 2)
            setup = f"In a fictional exchange, the first delegation comes from {pool[city_a]}. The second comes from {pool[city_b]}. "
            for split, template in [
                (
                    "active",
                    "The {x} will " + CUES[v][0] + " the {y}."
                    if v != "host"
                    else "The {x} will welcome the {y} as guests.",
                ),
                ("passive", SEEN[v]),
                ("paraphrase", FRESH[v]),
            ]:
                key = f"{split}-{pair}-{v}"
                for reverse in [0, 1]:
                    s, o = (city_a, city_b)[:: 1 - 2 * reverse]
                    x, y = ("first", "second")[:: 1 - 2 * reverse]
                    out.append(
                        dict(
                            id=key + "-" + str(reverse),
                            split=split,
                            pair=key,
                            group=a + "-" + b,
                            roles=[s, v, o],
                            city_a=pool[city_a],
                            city_b=pool[city_b],
                            prompt=setup + template.format(x=x, y=y),
                            target=f"{s} will {v} {o}.",
                        )
                    )
    assert len(out) == 792
    return out


def passive_train(train):
    # Use only the original 264 training annotations, with a new construction.
    out = []
    for r in train:
        assert r["split"] == "train"
        x, y = ("first", "second")[:: 1 - 2 * int(r["id"][-1])]
        p = r["prompt"].rsplit(". ", 1)[0] + ". " + SEEN[r["roles"][1]].format(x=x, y=y)
        out.append(dict(r, id="train-passive-" + r["id"], prompt=p))
    return out


if __name__ == "__main__":
    (SOURCE / "voice.json").write_text(
        json.dumps(build(), indent=1, ensure_ascii=False) + "\n"
    )
