"""Paired removal of the marginal MLP write from an already fitted 64-head lens.

Only the prefix branch changes. Both arms use the same current block output,
the same selected head order, and exactly 64 vocabulary projections per prompt.
"""

import json
import sys
import time
import numpy as np
import torch
from representation import representations, rms, signature
from screen import commit
from train import decode, HERE, DEST, SPLIT
from verify_run import setup


def build_vectors(h, c, d, maps, flat_ids):
    # Match the measured setup. Reuse both transported vectors, even their batch shape.
    reps = representations(h, c, d, maps)
    mapped_h = reps["mapped_state"]
    mapped_c = reps["mapped_pair"][:, :, 0]
    without = 0.5 * (rms(mapped_h)[:, None] + rms(mapped_c))
    with_mlp = reps["mapped_mix"]
    return tuple(t.flatten(0, 1).index_select(0, flat_ids) for t in (without, with_mlp))


@torch.no_grad()
def main(name):
    assert name in ("qwen", "olmo")
    folder = DEST / "qwen" if name == "qwen" else DEST
    manifest = folder / "manifest.json" if name == "qwen" else SPLIT
    plan = json.loads((folder / "plan.json").read_text())
    meta = json.loads(manifest.read_text())
    blocks = plan["blocks"]
    heads = plan["fixed_heads"]["fixed_mix"]
    order = np.asarray([blocks.index(j) * plan["heads"] + a for j, a in heads])
    assert len(order) == len(set(order)) == 64
    assert blocks == meta.get("blocks", list(range(31)))
    assert len(meta["test"]) == (329 if name == "qwen" else 227)
    sig = signature(
        HERE / "mlp_ablation.py",
        HERE / "representation.py",
        HERE / "verify_run.py",
        HERE / "train.py",
        HERE.parent / "context-components-v1/screen.py",
        folder / "plan.json",
        manifest,
    )
    dest = folder / "mlp-ablation"
    dest.mkdir(exist_ok=True)
    print("FROZEN ORDER", name, sig, len(heads), len(meta["test"]), flush=True)
    m, M, mask, fetch = setup(name, folder, meta, blocks)
    maps = M if name == "olmo" else M[blocks]
    selected = torch.tensor(order, device=maps.device)
    print("READY", name, tuple(maps.shape))
    start = time.monotonic()
    for i, case in enumerate(meta["test"]):
        file = dest / f"{i:03d}.npz"
        if file.is_file():
            with np.load(file) as z:
                assert str(z["signature"]) == sig and int(z["index"]) == i
            continue
        h, c, d, ck, _ = fetch(i, case["ids"])
        assert ck.min() > 0.98 and c.shape == d.shape
        without, full = build_vectors(h[blocks], c, d, maps, selected)
        assert without.shape == full.shape == (64, h.shape[-1])
        assert torch.isfinite(without).all() and torch.isfinite(full).all()
        # Use precisely the same scoring path and kernel shapes in both arms.
        ranks = [
            decode(m, mask, x, case["labels"]).cpu().numpy() for x in (without, full)
        ]
        # Old ranks enter only after scoring, to audit the replay.
        with np.load(folder / "eval" / file.name) as z:
            assert int(z["index"]) == i and str(z["item"]) == case["item"]
            assert str(z["task"]) == case["task"] and list(z["targets"]) == list(
                case["labels"]
            )
            assert np.array_equal(order, z["id_fixed_mix"])
            ref = z["fixed_mix"]
            assert ranks[0].shape == ranks[1].shape == ref.shape
            old_sig = str(z["signature"])
        commit(
            file,
            index=i,
            signature=sig,
            source_signature=old_sig,
            task=case["task"],
            item=case["item"],
            targets=list(case["labels"]),
            head_ids=order,
            no_delta=ranks[0],
            with_delta=ranks[1],
            min_cos=ck.cpu().numpy(),
            count_rank_changes=int((ref != ranks[1]).sum()),
        )
        if i < 2 or (i + 1) % 25 == 0 or i + 1 == len(meta["test"]):
            print(
                "SAVED",
                i + 1,
                "s",
                round(time.monotonic() - start, 2),
                "min_cos",
                ck.tolist(),
                flush=True,
            )
        del h, c, d, without, full
    print("COMPLETE", name, "peak_GB", torch.cuda.max_memory_allocated() / 1e9)


if __name__ == "__main__":
    main(sys.argv[1])
