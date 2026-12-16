"""Interchange one implied animal. The question may ask about either role."""

from make_sentence import NOUNS, VERBS
import json, re, random
from pathlib import Path
from itertools import product

ASK = {
    "help": ("giving help", "receiving help"),
    "chase": ("chasing the other", "being chased"),
    "feed": ("giving food", "receiving food"),
    "watch": ("watching the other", "being watched"),
    "teach": ("giving the lesson", "receiving the lesson"),
    "push": ("pushing the other", "being pushed"),
}


def generate():
    rng = random.Random(8221)
    nouns = list(NOUNS)
    records = []
    for i, v in product(range(12), VERBS):
        for flip in [0, 1]:
            shared = nouns[i]
            a, b = [nouns[(i + j) % 12] for j in rng.sample(range(4, 9), 2)]
            rev = (i + list(VERBS).index(v) + flip) % 2
            one, two = ("second", "first") if rev else ("first", "second")
            action = f" The {one} will {VERBS[v][0]} the {two}."

            def frame(new):
                left, right = [shared, new] if flip else [new, shared]
                return f"In this fable, the first animal {NOUNS[left][0]}. The second animal {NOUNS[right][0]}."

            role = flip ^ rev
            endings = [f" The animal {t} is the" for t in ASK[v]]
            prompts = [frame(x) + action + q for x in [a, b] for q in endings]
            assert not any(
                re.search(r"\b" + w + r"\b", t.lower())
                for t in prompts
                for w in [a, b, shared]
            )
            records.append(
                dict(
                    id=len(records),
                    original=a,
                    replacement=b,
                    shared=shared,
                    changed_role=role,
                    changed_clue=flip,
                    verb=v,
                    left=frame(a),
                    right=frame(b),
                    tail=action,
                    questions=endings,
                )
            )
    assert len(records) == 144
    return records


if __name__ == "__main__":
    (Path(__file__).parent / "srcdata" / "roleswap.json").write_text(
        json.dumps(generate(), indent=1) + "\n"
    )
