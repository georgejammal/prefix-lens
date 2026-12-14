"""Score only the extra seven pairs and previously unscored singletons."""

from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "qwen-readout200-v1"))
import kv
from shared import ANCHORS, CASES, grade, previous, setup, signature

ORIGINAL = previous.ROOT / "results/qwen-kv1000-v1/prompts"
OUT = previous.ROOT / "results" / HERE.name / "extra"


# Compare pairs alone with standalone states and mixed allocations at the same total
# budget.


@torch.inference_mode()
def main():
    sig = signature(__file__)
    print("LOADING", torch.cuda.get_device_name(), flush=True)
    model, maps, mask = setup()
    missing = np.setdiff1d(np.arange(63), ANCHORS)
    for i, case in enumerate(CASES):
        path = OUT / f"{i:03d}.npz"
        if path.exists():
            with np.load(path) as z:
                assert str(z["signature"]) == sig and int(z["index"]) == i
            continue
        _, d = kv.prepare(i, False, maps)
        coords = d["triples"][:1000]
        keys = coords.copy()
        keys[:, 1] = d["blocks"][keys[:, 1]]
        keys[:, 2] += 1
        assert len(np.unique(keys, axis=0)) == 1000
        with np.load(ORIGINAL / path.name) as z:
            assert int(z["index"]) == i and str(z["item"]) == case["item"]
            assert z["targets"].tolist() == list(case["labels"])
            assert np.array_equal(z["keys"][:7, 0], ANCHORS)
            assert np.array_equal(z["keys"][7:], keys[:993])

        # Keep the entire prior pairing order. Only seven new pairs need decoding.
        pairs = kv.compose(d, coords[993:], "jpp", 0.5)[len(ANCHORS) :]
        current = d["cur"]["jpp"][missing]
        # A standalone write gets the same native final normalization as a
        # current singleton. No extra mixture RMS scaling applies here.
        writes = d["write"]["jpp"].flatten(0, 1)
        assert len(writes) == 15 * (len(case["ids"]) - 1)
        assert len(current) == 56 and len(pairs) == 7
        vectors = torch.cat([pairs, current, writes])
        lists, hits = grade(model, mask, vectors, case["labels"])
        assert hits.shape == (len(vectors), len(case["labels"]))
        previous.commit(
            path,
            index=i,
            signature=sig,
            item=case["item"],
            targets=np.array(list(case["labels"])),
            extra_pair_keys=keys[993:],
            current_layers=missing,
            write_layers=d["blocks"],
            lists=lists,
            hits=hits,
        )
        if i % 50 == 0:
            print("SAVED", i + 1, "of", len(CASES), flush=True)
    print("COMPLETE", len(CASES), flush=True)


if __name__ == "__main__":
    main()
