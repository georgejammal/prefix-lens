"""Choose a readout with the true concept alone, then rank both concepts on it."""

import json
import os
import sys
from pathlib import Path

import torch
from cases import CASES
from core import LENS_REVISIONS, REVISIONS, Reader, read_queries
from lens_evals.eval_utils import candidate_token_ids
from search import Ranker, sums


# Compare separate searches for the target and foil with evaluation of both in the same
# frozen winning vector.


def select(reader, cache, positions, true_ids):
    (stages,) = read_queries(
        [cache], [true_ids], positions, reader.seven, 6, {}, "true"
    )
    last = positions[-1]
    width = len(reader.seven)
    current = [(last * width + slot,) for slot in range(width)]
    ranks = Ranker(cache, {"true": true_ids}).ranks(current, [0])[:, 0]
    slot = int(ranks.argmin())
    best_current = dict(rank=int(ranks[slot]), sites=[(last, reader.seven[slot])])
    assert best_current["rank"] == stages["current"]["rank"]
    # At tied target rank prefer the earliest search stage (lowest arity).
    sizes = [int(k) for k in stages if k.isdigit()]
    best_size = min(sizes, key=lambda n: (stages[str(n)]["rank"], n))
    return dict(vanilla=best_current, single=stages["1"], full=stages[str(best_size)])


def rank_in_vector(scores, ids, vocab):
    best = ids[int(scores[ids].argmax())]
    return 1 + int(
        ((scores > scores[best]) | ((scores == scores[best]) & (vocab < best))).sum()
    )


@torch.inference_mode()
def main(kind, root):
    torch.set_float32_matmul_precision("highest")
    reader = Reader(kind)
    reader.model._hf_model.eval()
    dest = root / "decoy-frozen" / kind
    dest.mkdir(parents=True, exist_ok=True)
    for case in CASES[90:] + CASES[:90]:
        name = case["name"] + ".json"
        path = dest / name
        if path.is_file():
            continue
        old = json.loads((root / "decoy-readout" / kind / name).read_text())
        seq = reader.encode(case["prompt"])
        assert (
            old["case"],
            old["ids"],
            old["layers"],
            old["model"],
            old["revision"],
            old["lens_revision"],
        ) == (case, seq, reader.seven, kind, REVISIONS[kind], LENS_REVISIONS[kind])
        forms = sorted(
            set(candidate_token_ids(reader.tok, case["intermediate"])) - reader.excluded
        )
        assert forms == old["forms"][0] and forms
        h, _ = reader.capture([seq])
        positions = list(range(len(seq)))
        cache = reader.cache(h[:, 0], reader.seven, positions)
        winners = select(reader, cache, positions, forms)

        decoy = sorted(
            set(candidate_token_ids(reader.tok, case["swap_to"])) - reader.excluded
        )
        assert decoy == old["forms"][1] and decoy and set(forms).isdisjoint(decoy)
        row = {
            k: old[k]
            for k in (
                "case",
                "ids",
                "forms",
                "layers",
                "revision",
                "lens_revision",
                "clean_answer_rank",
                "visible",
                "model",
            )
        }
        row.update(ranks={}, readouts={})
        vocab = torch.arange(cache.shape[1], device=cache.device)
        for method, winner in winners.items():
            sites = winner["sites"]
            group = tuple(
                p * len(reader.seven) + reader.seven.index(l) for p, l in sites
            )
            scores = sums(cache, [group])[0]
            ranks = [rank_in_vector(scores, ids, vocab) for ids in (forms, decoy)]
            assert ranks[0] == winner["rank"]
            row["ranks"][method] = ranks
            row["readouts"][method] = dict(
                sites=sites, weights=[1 / len(sites)] * len(sites)
            )
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(row, allow_nan=False))
        tmp.replace(path)
        print(kind, name, row["ranks"], flush=True)
        del cache, scores, h


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
