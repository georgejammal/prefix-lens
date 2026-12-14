"""Two-pass hidden-space search. Every returned list is a true masked top 10.
Refine high-overlap queries with small minimum-norm edits. No held-out target
or token identity is given to the search. Compare a residual-stream update
against restricting the update to the span of actual source vectors.
"""

import sys, time
from collections import defaultdict
import numpy as np
import torch
from source_data import FIT, COUNT, OUT, SAVE, raw, commit, freeze
from experiment import prep, views, hit_scores, summarize_scores, backgrounds
from proposals import LENSES, select
from competition import get_native, make_vectors
from heldout import read
from methods import top10
from surface import ranked


def plan(m):
    # Two matched schedules. Only the fit winner for each family is taken onward.
    selected = read(m, "final", "frozen")
    candidates = {}
    for mode in ["residual", "span"]:
        for alpha in [0.6, 1.0, 1.4]:
            for margin in [0.0, 0.35]:
                key = f"{mode}_{alpha}_{margin}"
                candidates[key] = dict(mode=mode, scale=alpha, margin=margin)
    return {
        l: {"source": selected[l]["strict"]["spec"], "settings": candidates}
        for l in LENSES
    }


def matrix(x, head, seen, mode):
    U = head[seen]
    # In decoder space (after gain), penalize the least-squares edit norm.
    # Kernel in the second branch is the projector onto the source-state span.
    if mode == "span":
        # Drop null directions if a short prefix repeats the same anchor.
        vals, vecs = torch.linalg.eigh(x @ x.T)
        keep = vals > vals[-1] * 1e-5
        basis = (x.T @ vecs[:, keep]) * vals[keep].rsqrt()
        projected = U @ basis
        design = projected @ basis.T
    else:
        design = U
    gram = design @ design.T
    ridge = gram.diag().mean() * (0.25 if mode == "span" else 0.05)
    gram.diagonal().add_(ridge.clamp_min(1e-8))
    return torch.linalg.solve_ex(gram, design, check_errors=False).result


def forecast(x, decoder, settings):
    W, g, mask = decoder
    x = x[:100] * g
    scores = x @ W.T
    proposal = ranked(scores, mask, k=1024)
    seeds = proposal[:, :10]
    union = torch.as_tensor(np.unique(seeds), device=x.device, dtype=torch.long)
    candidates = torch.as_tensor(proposal[7:], device=x.device, dtype=torch.long)
    # Lower only outputs which are already covered by the unedited proposals.
    # The active constraint is the tenth fresh ID for each query. No vocabulary
    # item is masked during the second pass beyond the original exclusion mask.
    available = ~torch.isin(candidates, union)
    rank = (available.cumsum(1) == 10).float().argmax(1)
    assert int(rank.min()) >= 10
    floor = scores[7:].gather(1, candidates.gather(1, rank[:, None]))
    excess = scores[7:, union] - floor
    spread = scores[7:].std(dim=1, keepdim=True, unbiased=False)
    results = {}
    for mode in sorted(set(cfg["mode"] for cfg in settings.values())):
        op = matrix(x, W, union, mode)
        for name, cfg in settings.items():
            if cfg["mode"] != mode:
                continue
            penalty = (excess + cfg["margin"] * spread).clamp_min(0)
            update = -cfg["scale"] * (penalty @ op)
            edited = x[7:] + update
            assert torch.isfinite(edited).all()
            more = top10(edited @ W.T, mask).cpu().numpy()
            full = np.concatenate([seeds, more])
            take = select(full)
            results[name] = (
                full,
                take,
                (update.norm(dim=1) / x[7:].norm(dim=1)).cpu().numpy(),
            )
    return results


def collect(m, fit, i, params, plans):
    decoder, maps, b = params
    x, r = raw(m, fit, i)
    e = get_native(m, fit, i, r)
    archive = dict(index=i, item=r["item"], task=r["task"], tokens=r["ids"])
    for l, z in views(x, maps).items():
        spec = plans[l]
        v, tr = make_vectors(
            z, backgrounds(z, b[l], i if fit else None), e, maps, l, spec["source"]
        )
        results = forecast(v, decoder, spec["settings"])
        archive[l + "__trace"] = tr[:100].cpu().numpy()
        for k, (bank, sel, ratio) in results.items():
            tag = l + "__" + k + "__"
            archive[tag + "raw"] = bank
            archive[tag + "selection"] = sel
            archive[tag + "magnitude"] = ratio
    return archive, r["labels"] if fit else None


@torch.inference_mode()
def main(m, stage):
    params = prep(m)
    folder = OUT / m / stage
    design = plan(m)
    sig = freeze(folder / "plan.json", design)
    stats = {l: defaultdict(list) for l in LENSES}
    start = time.time()
    for i in range(FIT[m]):
        f = SAVE / stage / m / "fit" / f"{i:03d}.npz"
        if not f.exists():
            a, y = collect(m, True, i, params, design)
            commit(f, dict(signature=sig, **a))
        else:
            _, r = raw(m, True, i)
            y = r["labels"]
        with np.load(f) as a:
            assert str(a["signature"]) == sig
            for l in LENSES:
                keys = [l + "__" + k + "__" for k in design[l]["settings"]]
                record = dict(
                    ids=np.stack([a[k + "raw"] for k in keys]),
                    chosen=np.stack([a[k + "selection"] for k in keys]),
                )
                stats[l][str(a["task"])].append(hit_scores(record, y))
        if i % 10 == 0:
            print("fit", i, round(time.time() - start, 1), flush=True)
    scores = {l: summarize_scores(stats[l], design[l]["settings"]) for l in LENSES}
    commit(folder / "feedback.json", scores)
    locked = {}
    for l in LENSES:
        settings = design[l]["settings"]
        keep = {}
        for family in ("residual", "span"):
            best = max(
                (k for k in settings if k.startswith(family)),
                key=lambda k: (scores[l][k][-1], scores[l][k][-2]),
            )
            keep[family] = settings[best]
        locked[l] = dict(source=design[l]["source"], settings=keep)
    sig = freeze(folder / "frozen.json", locked)
    print("LOCKED", sig, locked, flush=True)
    for i in range(COUNT[m]):
        f = folder / "test" / f"{i:03d}.npz"
        if f.exists():
            with np.load(f) as a:
                assert str(a["signature"]) == sig
            continue
        a, _ = collect(m, False, i, params, locked)
        commit(f, dict(signature=sig, **a))
        if i % 40 == 0:
            print("test", i, round(time.time() - start, 1), flush=True)
    commit(
        folder / "complete.json",
        dict(
            signature=sig,
            count=COUNT[m],
            peak_gb=torch.cuda.max_memory_allocated() / 1e9,
        ),
    )
    print("DONE", m, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
