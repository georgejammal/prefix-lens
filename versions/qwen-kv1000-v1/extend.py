"""Extend the frozen uniform KV sequence to 1,000. Only decode the 800 new rows."""

import hashlib
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "qwen-readout200-v1"))
import kv
from shared import ANCHORS, CASES, OUT as PRIOR, grade, previous, setup, signature

OUT = previous.ROOT / "results" / HERE.name
BUDGET = 1000
PREFIX = 200


# Extend the Qwen KV sweep to larger budgets and preserve the nested order.


@torch.inference_mode()
def main():
    old_sig = signature(kv.__file__)
    sig = hashlib.sha256(Path(__file__).read_bytes() + old_sig.encode()).hexdigest()
    folder = OUT / "prompts"
    folder.mkdir(parents=True, exist_ok=True)
    print("LOADING", torch.cuda.get_device_name(), flush=True)
    model, maps, mask = setup()
    for i, c in enumerate(CASES):
        dest = folder / f"{i:03d}.npz"
        if dest.is_file():
            with np.load(dest) as f:
                assert str(f["signature"]) == sig and int(f["index"]) == i
            continue
        _, data = kv.prepare(i, False, maps)
        coords = data["triples"][: BUDGET - len(ANCHORS)]
        keys = coords.copy()
        keys[:, 1] = data["blocks"][keys[:, 1]]
        keys[:, 2] += 1
        keys = np.vstack([np.column_stack((ANCHORS, [-1] * 7, [0] * 7)), keys])
        assert keys.shape == (BUDGET, 3) and len(np.unique(keys, axis=0)) == BUDGET
        with np.load(PRIOR / "kv" / dest.name) as f:
            j = f["names"].tolist().index("kv/uniform")
            assert str(f["signature"]) == old_sig and int(f["index"]) == i
            assert str(f["item"]) == c["item"] and f["targets"].tolist() == list(
                c["labels"]
            )
            assert np.array_equal(keys[:PREFIX], f[f"keys_{j}"])
            old_lists, old_hits = f["lists"][j], f["hits"][j]
        # compose prepends seven canonical anchors. All seven already exist in the archive.
        vectors = kv.compose(data, coords[PREFIX - len(ANCHORS) :], "jpp", 0.5)[
            len(ANCHORS) :
        ]
        assert len(vectors) == BUDGET - PREFIX
        lists, hits = grade(model, mask, vectors, c["labels"])
        previous.commit(
            dest,
            signature=sig,
            index=i,
            item=c["item"],
            task=c["task"],
            targets=np.array(list(c["labels"])),
            keys=keys.astype(np.int16),
            lists=np.concatenate([old_lists, lists]),
            hits=np.concatenate([old_hits, hits]),
        )
        if i % 50 == 0:
            print("CHECKPOINT", i + 1, "of", len(CASES), flush=True)
    print("COMPLETE", len(CASES), flush=True)


if __name__ == "__main__":
    main()
