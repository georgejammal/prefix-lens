"""Extend the frozen first 3,000 pairs without rescoring any of those lists."""

import hashlib, sys, json
import numpy as np
import torch
import pilot as p
from budgets import extended, BUDGETS
from pathlib import Path


def extend(run, c, sign, signature):
    i = c["index"]
    dest = p.OUT / run.kind
    record = dest / "extended" / f"{i:03d}.json"
    if record.exists():
        assert json.loads(record.read_text())["signature"] == signature
        return
    path = dest / "scores" / f"{i:03d}.json"
    if not path.exists():
        p.run_one(run, c, sign)
    base = json.loads(path.read_text())
    assert base["sign"] == sign and base["index"] == i
    ids, forms = p.inputs(run, c)
    T = ids.size(1)
    draws = extended(run.n, run.blocks, T, i)
    with np.load(dest / "ranks" / f"{i:03d}.npz") as bank:
        assert np.array_equal(bank["ids"], ids[0].cpu().numpy())
        assert np.array_equal(bank["coords"], draws[:3000])
        initial = bank["pair"]
    # Replay prefill and one cached position only. We don't capture old residuals
    # and never read generated answers. The OLMo main run is already complete.
    cache = run.forward(ids[:, :-1]).past_key_values
    with p.Capture(run.model, list(range(run.n)), run.blocks).hooks() as live:
        out = run.forward(ids[:, -1:], cache)
    assert torch.isfinite(out.logits).all()
    current = p.rms(
        torch.cat(
            [
                p.gpu_transfer(live.states[l], run.device).float() @ run.maps[l].T
                for l in range(run.n)
            ]
        )
    )
    # Deduplicate the previous writes before mapping, then stream the pair scores.
    xyz = draws[3000:]
    right = []
    index = np.empty(len(xyz), dtype=np.int64)
    offset = 0
    for j in run.blocks:
        slots = np.flatnonzero(xyz[:, 1] == j)
        pos, inv = np.unique(T - 1 - xyz[slots, 2], return_inverse=True)
        assert pos.min() >= 0 and pos.max() < T - 1
        w = p.gpu_transfer(live.writes(j, pos, T), run.device).float()
        right.append(p.rms(w @ run.maps[j].T))
        index[slots] = offset + inv.ravel()
        offset += len(pos)
    values = torch.cat(right)
    del right
    assert torch.isfinite(values).all() and torch.all(values.norm(dim=1) > 0)
    l = torch.as_tensor(xyz[:, 0], device=run.device)
    r = torch.as_tensor(index, device=run.device)
    results = []
    for a, b in zip(l.split(4096), r.split(4096)):
        results.append(
            p.ranks(
                run,
                0.5 * (current.index_select(0, a) + values.index_select(0, b)),
                forms,
            )
        )
    added = torch.cat(results).cpu().numpy()
    assert added.shape == (67000, 2) and added.min() > 0
    all_scores = np.vstack([initial, added])
    scores = {f"prefix_{b}": all_scores[:b].min(0).tolist() for b in BUDGETS}
    p.commit(
        dest / "extra-ranks" / f"{i:03d}.npz",
        pair=added,
        coords=xyz.astype(np.int16),
        signature=signature,
    )
    p.save(
        record,
        dict(index=i, model=run.kind, sign=sign, signature=signature, scores=scores),
    )
    print("EXTENDED", i, scores, flush=True)


@torch.inference_mode()
def main(kind):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    sign = p.digest()
    signature = hashlib.sha256(
        sign.encode()
        + Path(__file__).read_bytes()
        + (p.HERE / "budgets.py").read_bytes()
    ).hexdigest()
    run = p.Run(kind)
    cases = json.loads((p.HERE / "cases.json").read_text())
    assert len(cases) == 100
    for c in cases:
        p.inputs(run, c)
    print("READY", kind, signature, flush=True)
    with p.staged_dispatch() if kind == "qwen" else p.nullcontext():
        for c in cases:
            extend(run, c, sign, signature)
    print("COMPLETE", kind, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
