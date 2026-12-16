"""Fresh concept recovery. Score all, correct-only and held-out-label subsets."""

from engine import torch, tok_forms, read, save, SOURCE, HERE, scores, fingerprint
from lens_evals.eval_utils import next_token_matches_target
from collections import Counter


@torch.no_grad()
def run_extra(e, part):
    assert part == "extra"
    cases = read(SOURCE / "extra.json")
    if e.kind == "gemma":
        d = read(e.dest / "split.json")
        train = d["dev"] + d["fit"]
    else:
        train = read(HERE / "frozen" / "benchmark" / e.kind / "calibration.json")[
            "cases"
        ]
    fit_ids = {tuple(r["ids"]) for r in train}
    fit_labels = {v for c in train for tokens in c["labels"].values() for v in tokens}
    groups = Counter()
    for i, row in enumerate(cases):
        file = e.dest / part / f"{i:04d}.json"
        if file.exists():
            assert read(file)["case"] == row
            continue
        ids = e.encode(row["prompt"])
        assert tuple(ids) not in fit_ids
        accepted = {
            x: sorted(set(tok_forms(e.tok, x)) - e.exclude) for x in row["targets"]
        }
        visible = [x for x, t in accepted.items() if set(t) & set(ids)]
        unscored = [x for x, t in accepted.items() if not t]
        seen = [x for x, t in accepted.items() if set(t) & fit_labels]
        keep = [x for x in row["targets"] if x not in visible + unscored]
        result = dict(
            case=row,
            visible=visible,
            train_seen=seen,
            unscored=unscored,
            keep=keep,
            ids=ids,
            accepted=accepted,
        )
        if keep:
            (a, b), last = e.readout(ids)
            methods = {}
            for key, logits in [("J++", a), ("Prefix", b)]:
                methods[key] = scores(logits, [accepted[x] for x in keep]).T.tolist()
            result.update(methods=methods, cosine=e.cos)
            if "answer" in row:
                pred = e.tok.decode([int(e.m.unembed(last[None])[0].argmax())])
                result.update(
                    pred=pred, correct=next_token_matches_target(pred, row["answer"])
                )
            groups[row["task"]] += 1
        save(file, result)
        if i % 100 == 0:
            print("EXPANDED", i + 1, len(cases), groups)
    save(
        e.dest / "extra.json",
        dict(n=len(cases), sha256=fingerprint(SOURCE / "extra.json")),
    )
