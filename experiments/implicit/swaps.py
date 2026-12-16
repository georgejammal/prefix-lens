"""A prompt-specific causal test of a routed readout. The label selects sites only
after blind scoring. Every condition uses identical J++ coordinate interventions.
"""

import random, time, os
from contextlib import ExitStack
from collections import defaultdict
from engine import torch, tok_forms, read, save, SOURCE, scores, transfer
from lens_evals.eval_utils import resolve_swap_token
from workspace_lens.interventions.interventions import NEAR_PARALLEL_ABS_COSINE
from torch.nn.functional import normalize

SCALES = (0.5, 1.0, 2.0, 4.0)
# The extra scale eight is a diagnostic, reported outside the original grid.
STRENGTHS = (*SCALES, 8.0)


def facts(logits, old, new, mask):
    raw = logits.float()
    odds = raw[:, new].logsumexp(1) - raw[:, old].logsumexp(1)
    rank = scores(raw.index_fill(1, mask, -torch.inf), [old, new])
    return [
        dict(original=a, replacement=b, logodds=v)
        for (a, b), v in zip(rank.tolist(), odds.tolist())
    ]


def edge_scores(e, index, token):
    """Exact decomposition of the prefix-dependent score BEFORE final RMS.
    Hold the current state, softmax and observed RMS divisors fixed.
    For z=(h+c)/2+U((Ph)*(Qc)), the coefficient of c is u/2+Q^T((U^T u)*(Ph)).
    Return a signed scalar per token and the reconstruction error.
    """
    j, k = e.order[index]
    probs, val, W, scale = e.contrib[j]
    gain = e.m._final_norm.weight.float()
    if e.kind == "qwen":
        gain = 1 + gain
    u = e.m._lm_head.weight[token].float() * gain
    mod = e.interaction
    d = u / 2 + ((u @ mod.out.weight) * mod.left(e.h[index])) @ mod.right.weight
    w = transfer(d @ e.maps[j], W.device)
    if scale is not None:
        w = w * scale
    # Only head k is responsible for this list. Self is excluded after softmax.
    edge = probs[k, :-1] * (val[k, :-1] @ (w @ W[:, k].float()))
    return edge


def choose_sites(e, source_ids, ranks, T, seed):
    """Use at most 50 distinct input residuals for credited heads. A miss is
    retained with an empty intervention in the primary intention-to-treat table.
    """
    selected = []
    cand = []
    for slot, (j, k) in enumerate(e.order):
        if ranks[slot] > 10 or j == 0:
            continue
        selected.append((j, k))
        v = edge_scores(e, slot, source_ids[slot])
        # Attribution in units of the observed layer and head, ranked within a head.
        for p, x in enumerate(v.tolist()):
            if p > 0 and x > 0:
                cand.append((ranks[slot], slot, j - 1, p, x))
    # Rank within each head so a high-variance head doesn't consume the budget.
    ordered = []
    by = defaultdict(list)
    for rank, slot, j, p, s in cand:
        by[slot].append((rank, slot, j, p, s))
    for values in by.values():
        ordered.extend(
            (n, *item) for n, item in enumerate(sorted(values, key=lambda x: -x[-1]))
        )
    dense = {j: list(range(1, T)) for j in range(e.n)}
    top = defaultdict(list)
    leaders = defaultdict(list)
    for n, rank, slot, j, p, s in sorted(ordered):
        if p not in top[j] and sum(map(len, top.values())) < 50:
            top[j].append(p)
            if n == 0:
                leaders[j].append(p)
    cur = {j: [T - 1] for j, k in selected}
    rng = random.Random(1827 + seed)
    null = {
        j: sorted(rng.sample(range(1, T - 1), len(xs))) for j, xs in top.items() if xs
    }
    return {
        "dense": dense,
        "current": cur,
        "source": dict(top),
        "one_per_head": dict(leaders),
        "shuffle": null,
    }, selected


def atoms(e, src, dst):
    W = e.m._lm_head.weight[[src, dst]].float()
    U = torch.stack([normalize(W @ e.maps[j], dim=1) for j in range(e.n)])
    valid = ((U[:, 0] * U[:, 1]).sum(1).abs() <= NEAR_PARALLEL_ABS_COSINE).tolist()
    A = U.transpose(1, 2).contiguous()
    P = torch.linalg.pinv(A)
    return {
        j: (transfer(A[j], e.acts[j].device), transfer(P[j], e.acts[j].device))
        for j in range(e.n)
        if valid[j]
    }


def clamp(x, A, P, desired, mask):
    """Replace coordinates from the *clean* pass and preserve the live orthogonal residual."""
    y = x.float()
    z = y + ((desired - y @ P.T) @ A.T)
    return torch.where(mask, z.to(x.dtype), x)


@torch.no_grad()
def patch(e, ids, sites, src, dst, old, new):
    ap = atoms(e, src, dst)
    result = {}
    T = len(ids)
    axes = list(sites)
    masks = torch.zeros((e.n, len(axes), T, 1), dtype=torch.bool)
    for u, name in enumerate(axes):
        for j, pos in sites[name].items():
            if j in ap:
                masks[j, u, pos, 0] = True
    scales = torch.tensor(STRENGTHS, dtype=torch.float32)
    plans = {}
    for j, (A, P) in ap.items():
        if not masks[j].any():
            continue
        desired = (e.acts[j].float() @ P.T).flip(1)
        plans[j] = (A, P, desired, scales.to(A.device), masks[j].to(A.device))
    # Each batch contains multiple interventions and an unedited row.
    # We evaluate equal-length inputs and never modify the original prompt.
    for start in range(0, len(axes), 2):
        names = axes[start : start + 2]
        size = len(names) * len(scales)
        with ExitStack() as stack:
            for j, (A, P, base, grid, mask) in plans.items():
                if not masks[j, start : start + len(names)].any():
                    continue

                def apply(mod, inp, out, A=A, P=P, base=base, grid=grid, mask=mask):
                    raw = out if torch.is_tensor(out) else out[0]
                    x = raw[:-1].reshape(len(names), len(scales), T, -1)
                    targets = grid[None, :, None, None] * base[None, None]
                    newx = clamp(
                        x, A, P, targets, mask[start : start + len(names), None]
                    )
                    ret = torch.cat([newx.flatten(0, 1), raw[-1:]])
                    return ret if torch.is_tensor(out) else (ret, *out[1:])

                stack.callback(e.m.layers[j].register_forward_hook(apply).remove)
            final = []

            def store(mod, inp, out):
                final.append((out if torch.is_tensor(out) else out[0])[:, -1])

            stack.callback(e.m.layers[-1].register_forward_hook(store).remove)
            e.m.forward(torch.tensor([ids] * (size + 1), device=e.m.input_device))
            logits = e.m.unembed(transfer(final[0], e.device))
        stats = facts(logits, old, new, e.format)
        for u, name in enumerate(names):
            result[name] = dict(
                sites=int(masks[:, start + u].sum()),
                sham=stats[-1],
                grid={
                    str(s): stats[u * len(scales) + k] for k, s in enumerate(STRENGTHS)
                },
            )
    assert result["source"]["sites"] == result["shuffle"]["sites"]
    return result


@torch.no_grad()
def run_swaps(e, part):
    released = part == "swap_original"
    assert part in ("swap_original", "swap_more")
    trials = (
        read(SOURCE / "probe-swap.json")["items"]
        if released
        else [r for r in read(SOURCE / "hops.json") if "peer" in r]
    )
    folder = e.dest / part
    clean = 0
    start = time.time()
    for i, row in enumerate(trials):
        if i % int(os.environ.get("SHARDS", 1)) != int(os.environ.get("SHARD", 0)):
            continue
        path = folder / f"{i:04d}.json"
        if path.exists():
            saved = read(path)
            assert saved["trial"] == row
            clean += int("conditions" in saved)
            continue
        ids = e.encode(row["prompt"])
        rec = dict(index=i, trial=row, ids=ids)
        src, dst = [
            resolve_swap_token(e.tok, row[key])[0]
            for key in ["intermediate", "swap_to"]
        ]
        old, new, origin = [
            tok_forms(e.tok, row[k]) for k in ["answer", "swap_answer", "intermediate"]
        ]
        if (
            src is None
            or dst is None
            or src == dst
            or not old
            or not new
            or set(old) & set(new)
            or not origin
        ):
            save(path, dict(rec, skip="no distinct whole-token forms"))
            continue
        (a, b), last = e.readout(ids, retain=True)
        info = facts(e.m.unembed(last[None]), old, new, e.format)[0]
        ranks = scores(b, [origin])[:, 0].tolist()
        rec.update(
            clean=info,
            atom_ids=[src, dst],
            original_forms=old,
            replacement_forms=new,
            jpp=scores(a, [origin])[:, 0].tolist(),
            prefix=ranks,
        )
        if info["original"] != 1:
            save(path, dict(rec, skip="unclean"))
            continue
        # No replacement token, replacement answer or post-edit outcome enters site selection.
        labels = [origin[k] for k in b[:, origin].argmax(1).tolist()]
        sites, heads = choose_sites(e, labels, ranks, len(ids), i)
        result = patch(e, ids, sites, src, dst, old, new)
        rec.update(
            conditions=result,
            sites={k: v for k, v in sites.items() if k != "dense"},
            heads=heads,
        )
        save(path, rec)
        clean += 1
        if clean <= 2 or clean % 10 == 0:
            print(
                part,
                "eligible",
                clean,
                "scanned",
                i + 1,
                len(trials),
                round(time.time() - start, 1),
            )
    print("SWAPS", part, clean, len(trials))
