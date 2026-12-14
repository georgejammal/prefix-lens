import json
import os
from pathlib import Path
import re
import sys

import torch
from cases import CASES
from core import Reader, REVISIONS, LENS_REVISIONS, read_queries
from lens_evals.eval_utils import candidate_token_ids, formatting_token_ids_of


def score(reader, case, formatting):
    seq = reader.encode(case["prompt"])
    concepts = [case["intermediate"], case["swap_to"]]
    forms = [
        sorted(set(candidate_token_ids(reader.tok, word)) - reader.excluded)
        for word in concepts
    ]
    visible = [
        bool(set(ids).intersection(seq))
        or bool(
            re.search(
                r"(?<!\w)" + re.escape(word) + r"(?!\w)", case["prompt"], re.IGNORECASE
            )
        )
        for ids, word in zip(forms, concepts, strict=True)
    ]
    row = dict(case=case, ids=seq, forms=forms, visible=visible, layers=reader.seven)
    if not all(forms) or set(forms[0]).intersection(forms[1]):
        return dict(row, skip="missing or overlapping single-token concept forms")

    h, logits = reader.capture([seq])
    answer = candidate_token_ids(reader.tok, case["answer"])
    logits[0, formatting] = -torch.inf
    row["clean_answer_rank"] = (
        1 + int((logits[0] > logits[0, answer].max()).sum()) if answer else None
    )
    positions = list(range(len(seq)))
    cache = reader.cache(h[:, 0], reader.seven, positions)
    # One clean forward, one shared vocabulary cache, two independent target-guided beams.
    stages = read_queries([cache, cache], forms, positions, reader.seven, 6, {}, "pair")
    assert [s["count"] for s in stages[0].values()] == [
        s["count"] for s in stages[1].values()
    ]
    row["stages"] = stages
    row["ranks"] = dict(
        vanilla=[s["current"]["rank"] for s in stages],
        single=[s["1"]["rank"] for s in stages],
        full=[min(v["rank"] for k, v in s.items() if k.isdigit()) for s in stages],
    )
    return row


@torch.inference_mode()
def main(kind, dest):
    torch.set_float32_matmul_precision("highest")
    reader = Reader(kind)
    reader.model._hf_model.eval()
    formatting = list(formatting_token_ids_of(reader.tok, len(reader.head)))
    dest.mkdir(parents=True, exist_ok=True)
    # Emit the illustrative examples first. Each finished prompt is restartable.
    for case in CASES[90:] + CASES[:90]:
        path = dest / (case["name"] + ".json")
        if path.exists():
            continue
        row = score(reader, case, formatting)
        row.update(
            model=kind, revision=REVISIONS[kind], lens_revision=LENS_REVISIONS[kind]
        )
        temp = path.with_suffix(f".{os.getpid()}.tmp")
        temp.write_text(json.dumps(row, allow_nan=False))
        temp.replace(path)
        print(case["name"], row.get("ranks", row.get("skip")), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]) / sys.argv[1])
