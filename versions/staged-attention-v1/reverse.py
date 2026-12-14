"""Exploratory fifth batch. Isolate the earlier anchor, context mean and learned choice of attention rule."""

import json
import sys
from dataclasses import replace
from functools import lru_cache

import numpy as np
import torch
from design import CELLS, Recipe, fit_weights
from methods import decode, rms
from pooling import OFFSETS, layout, normalize, similarities, stats
from study import (
    BENCH,
    CAPTURE,
    COUNT,
    DATA,
    FIT,
    OUT,
    RUN,
    commit,
    freeze,
    load,
    states,
    weights,
)
from summarize_attention import score


@lru_cache(maxsize=160)
def spread(T, L):
    # Greedy farthest-point sampling on the normalized plane of legal earlier
    # (position, depth) pairs, without using prompt words or target information.
    p, d = np.mgrid[0 : T - 1, 0 : L - 1]
    xy = np.stack([p.ravel() / max(1, T - 2), d.ravel() / (L - 2)], axis=1)
    flat = (p * L + d).ravel()
    dist = np.full(len(flat), np.inf)
    index = int(np.square(xy - [0.5, 0.67]).sum(1).argmin())
    result = []
    for _ in range(min(100, len(flat))):
        result.append(int(flat[index]))
        dist = np.minimum(dist, np.square(xy - xy[index]).sum(1))
        index = int(dist.argmax())
    return tuple((result * ((99 // len(result)) + 1))[:100])


def plan(reference):
    policies = {}
    for pattern in ("original", "spread"):
        for tau in (0.01, 0.05, 0.25):
            for share in (0.35, 0.65):
                policies[f"{pattern}_{tau}_{share}"] = [
                    pattern,
                    Recipe("upper", tau=tau, share=share).obj(),
                ]
        policies[pattern + "_transfer"] = [pattern, reference]
    return policies


def controls(frozen, best):
    # Use identical positions, layer indices and weights within each comparison.
    result = {}
    for key, (pattern, raw) in (("original", ["original", frozen]), ("selected", best)):
        cfg = Recipe(**raw)
        result[key] = [pattern, cfg.obj()]
        result[key + "_anchor"] = [pattern, replace(cfg, share=0.0).obj()]
        result[key + "_mean"] = [pattern, replace(cfg, pool="mean", bias="none").obj()]
        result[key + "_context"] = [pattern, replace(cfg, share=1.0).obj()]
    result["spread_transfer"] = ["spread", frozen]
    return result


def run_cell(z, policies, decoder, trace):
    T, L, _ = z.shape
    flat = z.flatten(0, 1)
    pos = torch.arange(T * L, device=z.device)[None, :]
    offset = z.new_tensor([OFFSETS[i // 7] for i in range(100)])
    indices, alphas, fractions, effective = [], [], [], []
    sims = {}
    for pattern, raw in policies.values():
        cfg = Recipe(**raw)
        assert cfg.route == "upper"
        if pattern == "original":
            index, allowed = layout(T, L, "upper", 100, z.device)
        else:
            assert pattern == "spread"
            index = torch.tensor(spread(T, L), device=z.device)
            allowed = (pos // L == T - 1) & (pos % L > index[:, None] % L)
        key = (pattern, cfg.metric)
        if key not in sims:
            sims[key] = similarities(flat, index, allowed, cfg.metric)
        scores = sims[key] / (cfg.tau * offset[:, 0:1])
        if cfg.bias == "mid_depth":
            scores = scores - 2.0 * ((pos % L) / (L - 1) - 0.5).abs()
        elif cfg.bias in ("recent", "distant"):
            scores = (
                scores
                + (-1.0 if cfg.bias == "recent" else 1.0)
                * (pos // L - index[:, None] // L).abs().float().log1p()
            )
        alpha = normalize(scores, allowed, cfg.pool, T, L)
        share = (
            cfg.share * offset[:, 1:2] / (1.0 - cfg.share + cfg.share * offset[:, 1:2])
        )
        indices.append(index)
        fractions.append(share)
        alphas.append(alpha)
        effective.append(
            alpha - cfg.background * allowed.float() / allowed.sum(1, keepdim=True)
        )
    anchor, alpha, share = torch.cat(indices), torch.cat(alphas), torch.cat(fractions)
    assert (anchor // L < T - 1).all() and (alpha[:, :-L] == 0).all()
    assert torch.allclose(alpha.sum(1), torch.ones_like(share[:, 0]), atol=1e-4)
    # Only current-token keys are eligible. Decode the full vocabulary once per output.
    v = rms(torch.lerp(flat[anchor], torch.cat(effective)[:, -L:] @ z[-1], share))
    assert torch.isfinite(v).all()
    result = {"ids": decode(v, *decoder).cpu().numpy().reshape(len(policies), 100, 10)}
    if trace:
        summary, ix, mass = stats(anchor, alpha, share, T, L)
        result.update(
            names=np.array(list(policies)),
            baseline=decode(z[-1], *decoder).cpu().numpy(),
        )
        for field, arr in (
            ("anchor", anchor),
            ("summary", summary),
            ("key", ix),
            ("mass", mass),
        ):
            result[field] = (
                arr.cpu().numpy().reshape(len(policies), 100, *arr.shape[1:])
            )
    return result


@torch.inference_mode()
def main(model):
    torch.set_float32_matmul_precision("highest")
    print("reverse follow-up", model, torch.cuda.get_device_name(), flush=True)
    original = json.loads((OUT / model / "frozen.json").read_text())
    ref = {c: original[c]["policies"]["matched_upper"] for c in CELLS}
    designs = {c: plan(ref[c]) for c in CELLS}
    cases = json.loads((RUN / f"{model}.json").read_text())
    assert len(cases) == COUNT[model]
    heldout = {(x["task"], x["item"]) for x in cases}
    out = OUT / model / "reverse"
    data = DATA / "runs" / model / "reverse"
    sig = freeze(out / "fit-plan.json", designs)
    head, gain, maps, mask = weights(model)
    decoder = (head, gain, mask)
    assert set(mask.tolist()) == set(
        json.loads((BENCH / "vocabulary-mask.json").read_text())[model]
    )
    samples = {c: [] for c in CELLS}
    meta = []
    for i in range(FIT[model]):
        r = load(DATA / "fit" / model / f"{i:03d}.pt")
        assert (r["task"], r["item"]) not in heldout
        path = data / "fit" / f"{i:03d}.npz"
        if not path.is_file():
            z = states(r, model, maps, True)
            commit(
                path,
                dict(
                    signature=sig,
                    **{
                        c: run_cell(z[c], designs[c], decoder, False)["ids"]
                        for c in CELLS
                    },
                ),
            )
            del z
        with np.load(path) as f:
            assert str(f["signature"]) == sig
            for c in CELLS:
                ids = f[c]
                for forms in r["labels"].values():
                    hit = np.isin(ids, forms).any(2)
                    samples[c].append(
                        np.stack([hit[:, :b].any(1) for b in (7, 20, 50, 100)], axis=1)
                    )
        meta.extend([(r["task"], r["item"], len(r["labels"]))] * len(r["labels"]))
        if i % 10 == 0:
            print("fit", model, i + 1, "/", FIT[model], flush=True)
    w = fit_weights(meta)
    final, feedback = {}, {}
    for c in CELLS:
        result = np.einsum("t,tcb->cb", w, np.array(samples[c]))
        top = int(result[:, 2:].mean(1).argmax())
        name = list(designs[c])[top]
        final[c] = controls(ref[c], designs[c][name])
        feedback[c] = {
            "winner": name,
            "scores": dict(zip(designs[c], result.tolist(), strict=True)),
        }
        print("selected", c, name, result[top], flush=True)
    commit(out / "feedback.json", feedback)
    sig = freeze(out / "frozen.json", final)
    print("frozen before evaluation", sig, flush=True)
    for i, case in enumerate(cases):
        path = data / "test" / f"{i:03d}.npz"
        if path.exists():
            with np.load(path) as f:
                assert str(f["signature"]) == sig
            continue
        r = load(CAPTURE / model / f"{i:03d}.pt")
        assert all(r[k] == v for k, v in case.items())
        z = states(r, model, maps, False)
        record = {
            "signature": sig,
            "item": r["item"],
            "task": r["task"],
            "tokens": r["ids"],
        }
        for c in CELLS:
            for field, arr in run_cell(z[c], final[c], decoder, True).items():
                record[c + "_" + field] = arr
        commit(path, record)
        del z
        if i % 20 == 0:
            print("test", model, i + 1, "/", len(cases), flush=True)
    score(model, data / "test", out, BENCH, sig)
    print("finished reverse", model, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
