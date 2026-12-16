"""Double-cue control. Both cities occur in both prompts. Only the selector changes."""

from engine import torch, read, save, SOURCE, scores, tok_forms
from lens_evals.eval_utils import next_token_matches_target
import random


def make():
    rows = {x["name"]: x for x in read(SOURCE / "hops.json") if x.get("peer")}
    rng = random.Random(4723)
    cases = []
    for k, v in rows.items():
        if k >= v["peer"]:
            continue
        a, b = rng.sample([v, rows[v["peer"]]], 2)
        question = {
            "language": "The most widely spoken language in the country of the {} stop is",
            "capital": "The capital of the country of the {} stop is",
            "state": "The capital of the US state of the {} stop is",
        }[a["category"]]
        lead = f"The first stop was {a['city']}. The second stop was {b['city']}. "
        for name, item in [("first", a), ("second", b)]:
            text = lead + question.format(name)
            assert item["intermediate"].lower() not in text.lower().split()
            cases.append(
                dict(
                    pair=k,
                    choice=name,
                    prompt=text,
                    answer=item["answer"],
                    target=item["intermediate"],
                    foil=item["swap_to"],
                    type=item["category"],
                )
            )
    return cases


@torch.no_grad()
def run_double(e):
    cases = read(SOURCE / "distractors.json")
    for i, r in enumerate(cases):
        path = e.dest / "double" / f"{i:04d}.json"
        if path.exists():
            continue
        ids = e.encode(r["prompt"])
        groups = [
            sorted(set(tok_forms(e.tok, r[key])) - e.exclude)
            for key in ["target", "foil"]
        ]
        if (
            not all(groups)
            or set(groups[0]) & set(groups[1])
            or set(ids) & set(sum(groups, []))
        ):
            save(path, dict(case=r, skip="surfaces"))
            continue
        (a, b), last = e.readout(ids)
        pred = e.tok.decode([int(e.m.unembed(last[None])[0].argmax())])
        methods = {
            m: scores(z, groups).T.tolist() for m, z in [("J++", a), ("Prefix", b)]
        }
        save(
            path,
            dict(
                case=r,
                ids=ids,
                pred=pred,
                correct=next_token_matches_target(pred, r["answer"]),
                methods=methods,
                cosine=e.cos,
            ),
        )
        if i % 100 == 0:
            print("TWO CITIES", i, len(cases))
    print("COMPLETE double", len(cases))
    if not (e.dest / "factor" / "metrics.json").is_file():
        from factor import run_factor

        run_factor(e)


if __name__ == "__main__":
    rows = make()
    assert len(rows) == 432
    save(SOURCE / "distractors.json", rows)
    print(len(rows), rows[:1])
