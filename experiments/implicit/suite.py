"""Matched tests with independent prompt-level resumption and a shared forward pass."""

import sys, time
from engine import (
    Engine,
    HERE,
    SOURCE,
    staged_dispatch,
    torch,
    read,
    save,
    tok_forms,
    scores,
)
from lens_evals.eval_utils import next_token_matches_target
from statistics import mean
from collections import defaultdict

METHODS = ["J++", "Prefix"]


def gemma_controls(e, part):
    raw = (
        read(SOURCE / "same.json")[part]
        if part == "same_test"
        else read(SOURCE / (part + ".json"))
    )
    keep = []
    for j, row in enumerate(raw):
        ids = e.encode(row["prompt"])
        task = row.get("task", "arithmetic")
        gold = row["gold"] if "gold" in row else row["intermediates"][0]
        foil = row["foil"]
        a, b = [tok_forms(e.tok, x, task == "arithmetic") for x in (gold, foil)]
        case = dict(
            ids=ids,
            task=task,
            item=row["name"],
            gold=gold,
            foil=foil,
            answer=row.get("answer", row.get("target")),
            index=j,
        )
        if part == "official":
            if a and not set(a) & set(b):
                case["labels"] = {"accepted": a}
                if b:
                    case["labels"]["alt"] = b
                keep.append(case)
        else:
            case["labels"] = {"y": a, "foil": b}
            ok = bool(a and b and not set(a) & set(b) and not set(ids) & set(a + b))
            if j % 2 == 0:
                prev, prev_ok = case, ok
            elif prev_ok and ok:
                assert prev["gold"] == foil and prev["foil"] == gold
                keep.extend([prev, case])
    return keep


def cohort(e, part):
    if e.kind == "gemma":
        if part == "test":
            return read(e.dest / "split.json")[part]
        return gemma_controls(e, part)
    # The auxiliary analyses used the untrimmed prompt set. The main CLI
    # reads test.json, the five-task evaluation on normalized prompts.
    file = "format_reference" if part == "test" else part
    return read(HERE / "frozen" / "benchmark" / e.kind / (file + ".json"))


def evaluate(e, part):
    cases = cohort(e, part)
    if part == "official":
        lookup = {r["name"]: r for r in read(SOURCE / "official.json")}
    rows = []
    for i, c in enumerate(cases):
        path = e.dest / part / f"{i:04d}.json"
        if not path.exists():
            math = c["task"] == "arithmetic"
            lab = c["labels"].copy()
            if part == "official":
                row = lookup[c["item"]]
                assert c["ids"] == e.encode(row["prompt"]), (
                    c["ids"],
                    e.encode(row["prompt"]),
                )
                for k, v in [
                    ("operation", row["intermediates"][1]),
                    ("opfoil", row["opfoil"]),
                ]:
                    if forms := tok_forms(e.tok, v, True):
                        lab[k] = forms
            (a, b), last = e.readout(c["ids"], math)
            mask = set(e.masks["arithmetic" if math else "general"].tolist())
            assert all(set(v) - mask for v in lab.values())
            result = {
                m: scores(z, list(lab.values())).T.tolist()
                for m, z in zip(METHODS, [a, b])
            }
            hit = {
                m: mean(min(t) <= 10 for t in rs[: len(lab) if part == "test" else 1])
                for m, rs in result.items()
            }
            out = dict(case=c, methods=result, labels=lab, recall=hit, cosine=e.cos)
            if part == "official":
                pred = e.tok.decode([int(e.m.unembed(last[None])[0].argmax())])
                out.update(
                    pred=pred, correct=next_token_matches_target(pred, c["answer"])
                )
            save(path, out)
        row = read(path)
        assert row["case"] == c
        rows.append(row)
        if i == 0 or (i + 1) % 50 == 0:
            print(part, i + 1, len(cases), row["cosine"])
    totals = {}
    for m in METHODS:
        tasks = defaultdict(list)
        for r in rows:
            tasks[r["case"]["task"]].append(r["recall"][m])
        if tasks:
            totals[m] = mean([mean(xs) for xs in tasks.values()])
    print("DONE", part, len(rows), totals)
    save(e.dest / (part + ".json"), dict(count=len(rows), totals=totals))
    if (
        part == "test"
        and e.kind == "gemma"
        and not any(c["task"] == "poetry" for c in cases)
    ):
        extra_poetry(e)


def extra_poetry(e):
    # Diagnostic only. Without a held-out correct poem the official 5-task
    # macro is undefined. Do not pool this unfiltered set into it.
    from lens_evals.readout_evals.readout_eval_items import load_readout_eval_items
    from lens_evals.readout_evals.readout_evals import _item_readout_and_candidates

    omit = {r["item"] for r in read(e.dest / "split.json")["dev"]}
    records = []
    for item in load_readout_eval_items(slugs=["poetry"]):
        if item.name in omit:
            continue
        rec = _item_readout_and_candidates(e.m, item, 512)
        if rec is None:
            continue
        ids = rec.input_ids_Int_1S[0, : rec.readout_position + 1].tolist()
        labels = rec.candidate_ids_by_intermediate
        (a, b), _ = e.readout(ids)
        records.append(
            dict(
                item=item.name,
                labels=labels,
                ids=ids,
                methods={
                    m: scores(z, list(labels.values())).T.tolist()
                    for m, z in zip(METHODS, [a, b])
                },
            )
        )
    save(e.dest / "poetry_unfiltered.json", records)
    print("SEPARATE POETRY", len(records))


def run(e=None, parts=None):
    kind = sys.argv[1]
    if e is None:
        e = Engine(kind)
    # A readout job can lose its allocation during a slow model load.
    # Complete those cohorts while the next generalization worker has
    # the same frozen model in memory. A complete split is never refit.
    if kind == "qwen" and parts is None and sys.argv[2:] == ["extra", "sentence"]:
        missing = [
            p
            for p in ["official", "test", "contrast", "same_test"]
            if not (e.dest / (p + ".json")).is_file()
        ]
        parts = missing + sys.argv[2:]
    with staged_dispatch():
        for part in sys.argv[2:] if parts is None else parts:
            t = time.time()
            if part in ["official", "test", "contrast", "same_test"]:
                evaluate(e, part)
            elif part == "suppression":
                from suppress import run_suppression

                run_suppression(e)
            elif part.startswith("swap"):
                from swaps import run_swaps

                run_swaps(e, part)
            elif part == "delegations":
                from delegations import run_delegations

                run_delegations(e)
            elif part == "roleswap":
                from role_patch import run_roleswap

                run_roleswap(e)
            elif part == "lexical":
                from lexical import run_lexical

                run_lexical(e)
            elif part == "novel":
                from open_words import open_test

                open_test(e)
            elif part == "cross":
                from cross_donor import cross

                cross(e)
            elif part == "factor":
                from factor import run_factor

                run_factor(e)
            elif part == "double":
                from distractor import run_double

                run_double(e)
            elif part == "donor":
                from donor import run_donor

                run_donor(e)
            elif part.startswith("sentence"):
                from sentences import run_sentence

                run_sentence(e, part)
            else:
                from expansion import run_extra

                run_extra(e, part)
            print(
                "FINISHED",
                kind,
                part,
                round(time.time() - t, 1),
                torch.cuda.max_memory_allocated() / 1e9,
            )


if __name__ == "__main__":
    run()
