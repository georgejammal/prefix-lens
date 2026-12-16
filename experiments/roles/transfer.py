"""A second test. The source now depends on the verb even with fixed argument order.
Never select or orient a head on these examples. Existing dev features are reused.
"""

import json, hashlib
from pathlib import Path


def generate():
    here = Path(__file__).resolve().parent
    base = json.loads((here / "prompts.json").read_text())
    rows = []
    for r in base[224:]:
        # Cross the same verb family, both subject orders, both list orders.
        sub, ob = ["first", "second"][:: 1 - 2 * r["rev"]]
        inverse = r["voice"] == "passive"
        # In the inverse wording the recipient occurs first. Reversing this bit
        # leaves the subject fixed if rev is reversed too.
        if inverse:
            sub, ob = ob, sub
        if r["verb"] == "fund":
            verb = "grant"
            mid = "received a grant from" if inverse else "sent a grant to"
            queries = ["sending the grant", "receiving the grant"]
        else:
            verb = "loan"
            mid = "borrowed a laptop from" if inverse else "lent a laptop to"
            queries = ["lending the laptop", "borrowing the laptop"]
        clause = f"The {sub} {mid} the {ob}."
        text = r["event"].rsplit(". ", 1)[0] + ". " + clause
        assert all(w not in text for w in r["names"])
        rows.append(
            dict(
                r,
                verb=verb,
                event=text,
                voice="inverse" if inverse else "direct",
                questions=[
                    " The home country of the delegation " + s + " is" for s in queries
                ],
            )
        )
    assert len(set(v["event"] for v in rows)) == 528
    return rows


if __name__ == "__main__":
    p = Path(__file__).with_name("transfer-prompts.json")
    p.write_text(json.dumps(generate(), ensure_ascii=False, indent=1) + "\n")
