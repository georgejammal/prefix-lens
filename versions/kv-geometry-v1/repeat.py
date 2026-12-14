"""Confirm selected methods on new random orders with the same paired prompts."""

from pathlib import Path
import hashlib
import json
import sys
import time
import numpy as np
import torch
import engine as e
from geometry import SEED, bank, draw

HERE = Path(__file__).resolve().parent
REPEATS = 4


def selection(n, blocks, length, idx, methods):
    assert methods[0] == "native" and len(methods) == len(set(methods))
    arms = {}
    for s in range(1, REPEATS + 1):
        choices = draw(n, blocks, length, idx, repeat=s)
        for name in methods:
            arms["native" if (s == 1 and name == "native") else f"{s}/{name}"] = (
                choices[name]
            )
    return bank(arms)


def signature(methods):
    return hashlib.sha256(
        b"".join(
            (HERE / p).read_bytes() for p in ["engine.py", "geometry.py", "repeat.py"]
        )
        + json.dumps(methods).encode()
    ).hexdigest()


@torch.inference_mode()
def main(kind, shard, workers):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    methods = json.loads((HERE / "shortlist.json").read_text())
    digest = signature(methods)
    cases = json.loads((e.ROOT / "readout-ablation-v2" / f"{kind}.json").read_text())
    print(
        "START",
        kind,
        shard,
        workers,
        torch.cuda.get_device_name(),
        methods,
        digest,
        flush=True,
    )
    run = e.qwen() if kind == "qwen" else e.Run("olmo")
    t0 = time.monotonic()
    print("READY", kind, shard, flush=True)
    for ix in range(shard, len(cases), workers):
        case = cases[ix]
        path = e.OUT / kind / "repeat" / f"{ix:03d}.npz"
        if path.exists():
            with np.load(path) as f:
                assert str(f["signature"]) == digest and str(f["item"]) == case["item"]
            continue
        raw = e.load_pt(e.scoring.STORE / "readout-ablation-v2" / kind / f"{ix:03d}.pt")
        assert raw["revision"] == e.REVS[kind] and all(
            raw[k] == case[k] for k in ("item", "index", "task")
        )
        assert len(raw["ids"]) == case["length"]
        coords, indices = selection(run.n, run.blocks, case["length"], ix, methods)
        rec = (
            e.qwen_states(run, ix, raw)
            if kind == "qwen"
            else e.olmo_states(run, ix, raw)
        )
        decoded = e.prepare(run, rec, coords)
        ranks, _ = e.ranks_for_bank(run, decoded, raw["labels"])
        r = ranks[indices.clip(min=0)]
        r[indices < 0] = np.iinfo(r.dtype).max
        best = r.argmin(axis=1)
        shape = (REPEATS, len(methods), -1)
        e.scoring.commit(
            path,
            signature=digest,
            index=ix,
            item=case["item"],
            task=case["task"],
            targets=list(raw["labels"]),
            methods=methods,
            ids=raw["ids"],
            repeats=REPEATS,
            seeds=[SEED + ix + s * 1000000 for s in range(1, REPEATS + 1)],
            sizes=(indices >= 0).sum(1).reshape(REPEATS, -1),
            best=r.min(1).reshape(shape),
            winner=best.reshape(shape),
            hits=(r <= 10).sum(axis=1).reshape(shape),
            **decoded[-1],
        )
        if ix // workers < 2 or ix // workers % 25 == 24 or ix + workers >= len(cases):
            print(
                "DONE",
                kind,
                shard,
                ix + 1,
                len(cases),
                round(time.monotonic() - t0, 1),
                len(coords),
                flush=True,
            )
        del rec, decoded, ranks, r
    print("COMPLETE", kind, shard, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
