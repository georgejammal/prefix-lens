"""Reproduce selection from archived fit statistics and cluster IDs with no prompt or target access."""

import numpy as np
from report import DEST, OUT, json, write, sys
from select_heads import Selector


def audit(model):
    folder = DEST if model == "olmo" else DEST / "qwen"
    selector = Selector(dict(np.load(folder / "selector.npz")))
    plan = json.loads((folder / "plan.json").read_text())
    blocks = np.array(plan["blocks"])
    H = plan["heads"]
    bank = selector.K
    n = 227 if model == "olmo" else 329
    zero = np.zeros((len(blocks), H))
    # Old head set used in city-language swaps, selected independently of this experiment.
    old = set()
    if model == "olmo":
        d = OUT / "context-components-v1/olmo/routing/traces"
        effect = sum(
            np.load(d / f"{name}-natural.npz")["effect"] for name in ("cairo", "moscow")
        )
        old = set(np.argsort(-effect.ravel(), kind="stable")[:8])
    usage = np.zeros((bank,), int)
    active = np.zeros((bank,), int)
    fixed = selector.fixed["fixed_mix"]
    overlap = []
    mix_hits = []
    for i in range(n):
        with np.load(folder / "eval" / f"{i:03d}.npz") as z:
            # Only cluster IDs are required for the supervised selectors.
            expected = selector.select(z["context"], zero, zero, i)
            for k, v in expected.items():
                if k in ("impact", "strength"):
                    continue
                assert np.array_equal(z["id_" + k], v), (i, k)
            ix = expected["ctx_mix"]
            usage[ix] += 1
            active[ix] += (z["ctx_mix"] <= 10).any(1)
            overlap.append(len(set(ix) & set(fixed)) / len(fixed))
            mix_hits.append(z["fixed_mix"] <= 10)
    rows = []
    hist = np.concatenate(mix_hits, axis=1)
    for j, h in enumerate(fixed):
        picked = hist[j]
        rows.append(
            dict(
                model=model,
                order=j + 1,
                layer=blocks[h // H],
                head=h % H,
                targets_recovered=int(picked.sum()),
                only_hit_among_64=int((picked & (hist.sum(0) == 1)).sum()),
                extra_in_frozen_order=int((picked & ~hist[:j].any(0)).sum()),
                context_mix_times_selected=usage[h],
                context_mix_success_prompts=active[h],
                old_city_head=(int(h in old) if model == "olmo" else ""),
            )
        )
    assert sum(r["extra_in_frozen_order"] for r in rows) == hist.any(0).sum()
    depth = blocks[fixed // H]
    print(
        model,
        n,
        "reproduced without labels, fixed vs conditional mean overlap",
        np.mean(overlap),
        "late",
        int((depth >= ((32 if model == "olmo" else 64) // 2)).sum()),
        "of 64; early",
        int((depth < 5).sum()),
    )
    if old:
        print(
            "Prior heads among 64",
            [(int(h // H), int(h % H)) for h in fixed if h in old],
        )
    write(folder / "fixed-mix-heads.csv", rows)
    return rows


if __name__ == "__main__":
    for m in sys.argv[1:] or ("olmo", "qwen"):
        audit(m)
