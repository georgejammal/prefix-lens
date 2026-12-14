"""Exhaustively grade the frozen full-prefix bank; selectors never consume this file."""

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "qwen-prefix100-v1"))
from worker import previous, transported_states, native_logits, fingerprint
from search import candidate_bank, make_vectors, ANCHORS

OUT = previous.ROOT / "results" / HERE.name


# Score the entire fixed candidate pool offline to establish the best possible union for
# that pool. The oracle sees the labels.


def audit(bank, hits, source, case, parent_signature):
    ref = {tuple(k): i for i, k in enumerate(bank.tolist())}
    assert len(ref) == 10000
    with np.load(source) as f:
        assert (
            str(f["signature"]) == parent_signature and int(f["index"]) == case["index"]
        )
        assert str(f["item"]) == case["item"] and f["targets"].tolist() == list(
            case["labels"]
        )
        ix = np.array([ref.get(tuple(k), -1) for k in f["union"].tolist()])
        for name, choice in zip(f["names"], f["chosen"]):
            window, cap, _ = name.split("/")
            if window == "full":
                assert ((ix[choice] >= 0) & (ix[choice] < int(cap))).all()
        known = ix >= 0
        diff = np.argwhere(hits[ix[known]] != f["hits"][known])
        return int(known.sum()), diff, ix[known]


@torch.inference_mode()
def run(shard):
    assert torch.cuda.device_count() == 1 and shard in (0, 1)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    cases = json.loads((previous.HERE / "qwen.json").read_text())
    assert len(cases) == 329 and sum(len(c["labels"]) for c in cases) == 526
    parent = fingerprint()
    signature = hashlib.sha256(
        Path(__file__).read_bytes() + parent.encode()
    ).hexdigest()
    source = previous.ROOT / "results/qwen-prefix100-v1/prompts"
    dest = OUT / "prompts"
    dest.mkdir(exist_ok=True, parents=True)
    print("LOADING", shard, torch.cuda.get_device_name(), flush=True)
    model, maps, mask = previous.params()
    print("READY", shard, signature, flush=True)
    for count, i in enumerate(range(shard, len(cases), 2), 1):
        path = dest / f"{i:03d}.npz"
        if path.is_file():
            with np.load(path) as f:
                assert str(f["signature"]) == signature and int(f["index"]) == i
            continue
        case = cases[i]
        bank = candidate_bank(len(case["ids"]), 20261211 + 100003 * i)
        assert bank.shape == (10000, 2) and tuple(bank[:7, 0]) == ANCHORS
        z = transported_states(i, case, maps)
        readouts = make_vectors(z, bank)
        ids = [
            torch.as_tensor(forms, device=z.device) for forms in case["labels"].values()
        ]
        batches = []
        # Use the identical dtype, exclusion mask, projection batch size and
        # strict-greater target rank as in the deployed 100-list comparison.
        for block in readouts.split(100):
            logits = native_logits(model, block, mask)
            cutoff = logits.topk(10, dim=1).values[:, -1]
            best = torch.stack([logits.index_select(1, x).amax(1) for x in ids], dim=1)
            finite = torch.isfinite(best) & torch.isfinite(cutoff[:, None])
            batches.append(torch.stack((best >= cutoff[:, None], finite), dim=-1))
            del logits
        graded = torch.cat(batches).cpu().numpy()
        assert graded[:, :, 1].all()
        hits = graded[:, :, 0]
        known, changes, ix = audit(bank, hits, source / path.name, case, parent)
        if len(changes):
            print("AUDIT DIFFERENCES", i, len(changes), flush=True)
        previous.commit(
            path,
            signature=signature,
            parent=parent,
            index=i,
            item=case["item"],
            task=case["task"],
            targets=np.array(list(case["labels"])),
            bank=bank.astype(np.int16),
            hits=hits,
            overlap=known,
            mismatches=changes,
            overlap_indices=ix.astype(np.int16),
        )
        if count == 1 or count % 25 == 0:
            print(
                "CHECKPOINT",
                shard,
                count,
                "prompt",
                i,
                "candidates",
                len(bank),
                flush=True,
            )
    previous.atomic_json(
        OUT / f"done-{shard}.json",
        dict(shard=shard, signature=signature, job=os.environ["SLURM_JOB_ID"]),
    )
    print("COMPLETE", shard, flush=True)


if __name__ == "__main__":
    run(int(sys.argv[1]))
