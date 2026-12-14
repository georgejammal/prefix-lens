"""One GPU per model. Finish and score a fitting round before designing its successor."""

import hashlib
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch
from design import (
    BATCHES,
    BUDGETS,
    CELLS,
    Recipe,
    fit_weights,
    grade_stage,
    prioritize,
    promote,
    propose,
)
from methods import decode, greedy, project, rms
from pooling import mix, stats
from score import weights
from settings import CAPTURE, COUNT, REV, ROOT, RUN, STORAGE, N, schedules

DATA = STORAGE / "staged-attention-v1"
OUT = ROOT / "results" / "staged-attention-v1"
BENCH = ROOT / "blind-prefix-v1" / "benchmark"
FIT = {"qwen": 80, "olmo": 54}
SCREEN = 20


def load(path):
    return torch.load(path, map_location="cpu", mmap=True, weights_only=True)


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def commit(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    if path.suffix == ".json":
        temp.write_text(json.dumps(data, indent=1, sort_keys=True))
    else:
        with temp.open("wb") as f:
            np.savez_compressed(f, **data)
    temp.replace(path)


def freeze(path, plan):
    if path.is_file():
        assert json.loads(path.read_text()) == plan, path
    else:
        commit(path, plan)
    return fingerprint(plan)


def states(r, model, maps, fit):
    layers = list(range(N[model]))
    assert r["revision"] == REV[model] and r["layers"] == layers
    if fit:
        assert r["overlap"] > 0.95
        x = r["states"]
    else:
        x = torch.cat([r["past"], r["current"][:, None]], dim=1)
    assert x.shape[:2] == (len(layers), len(r["ids"])) and len(r["ids"]) >= 2
    x = x.to("cuda", torch.float32)
    jpp = project(x, maps, layers)
    raw = rms(x.transpose(0, 1).contiguous())
    assert torch.isfinite(raw).all() and torch.isfinite(jpp).all()
    seven = schedules(len(layers))["seven"]
    return {
        "logit-full": raw,
        "logit-seven": raw[:, seven].contiguous(),
        "jpp-full": jpp,
        "jpp-seven": jpp[:, seven].contiguous(),
    }


def evaluate(z, recipes, n, decoder, trace=False, which=None):
    head, gain, mask = decoder
    merged, anchors, alpha, share = mix(z, recipes, n)
    if which is not None:
        take = torch.tensor(which, device=z.device, dtype=torch.long)
        merged, anchors, alpha, share = (
            x[take] for x in (merged, anchors, alpha, share)
        )
    assert torch.isfinite(merged).all() and torch.isfinite(alpha).all()
    assert torch.allclose(alpha.sum(1), torch.ones_like(share[:, 0]), atol=1e-4)
    assert (alpha.gather(1, anchors[:, None]) == 0).all()
    output = {"ids": decode(merged, head, gain, mask).cpu().numpy()}
    if trace:
        summary, ix, value = stats(anchors, alpha, share, *z.shape[:2])
        output.update(
            anchor=anchors.cpu().numpy().astype(np.int16),
            summary=summary.cpu().numpy(),
            key=ix.cpu().numpy().astype(np.int16),
            mass=value.cpu().numpy(),
        )
    return output


def stage(model, k, prior, train, params, directory, out, heldout):
    head, gain, maps, mask = params
    cfg = {cell: propose(k, prior[cell]) for cell in CELLS}
    plan = {
        "model": model,
        "round": k + 1,
        "revision": REV[model],
        "screen": SCREEN,
        "previous_feedback": fingerprint(prior),
        "recipes": {cell: [c.obj() for c in group] for cell, group in cfg.items()},
    }
    sig = freeze(out / f"round-{k + 1}-plan.json", plan)
    print("round", k + 1, "frozen", len(cfg[CELLS[0]]), "per cell", sig, flush=True)
    fit_start = time.perf_counter()
    hit = defaultdict(list)
    diversity = defaultdict(list)
    meta = []
    seen = set()
    for i, path in enumerate(train):
        dest = directory / f"round-{k + 1}" / f"{i:03d}.npz"
        r = load(path)
        key = r["task"], r["item"]
        assert key not in heldout and key not in seen
        seen.add(key)
        if not dest.exists():
            src = states(r, model, maps, True)
            saved = {"signature": sig, "task": key[0], "item": key[1]}
            for cell in CELLS:
                ids = evaluate(src[cell], cfg[cell], SCREEN, (head, gain, mask))["ids"]
                saved[cell] = ids.reshape(len(cfg[cell]), SCREEN, 10)
            commit(dest, saved)
            del src
        with np.load(dest) as f:
            assert str(f["signature"]) == sig and key == (
                str(f["task"]),
                str(f["item"]),
            )
            for cell in CELLS:
                ids = f[cell]
                assert ids.shape == (BATCHES[k], SCREEN, 10)
                for forms in r["labels"].values():
                    hit[cell].append(np.isin(ids, forms).any(2))
                # Number of unique top-ten sets, ignoring rank permutations.
                ordered = np.ascontiguousarray(np.sort(ids, axis=-1))
                code = ordered.view(
                    np.dtype((np.void, 10 * ordered.dtype.itemsize))
                ).reshape(ids.shape[:2])
                code.sort(axis=1)
                diversity[cell].append(1 + (code[:, 1:] != code[:, :-1]).sum(1))
        meta.extend([(*key, len(r["labels"]))] * len(r["labels"]))
        if i % 10 == 0 or i + 1 == len(train):
            print("fit", model, k + 1, i + 1, "/", len(train), flush=True)
    w = fit_weights(meta)
    matrix = {}
    summary = {}
    for cell in CELLS:
        m = np.stack(hit[cell])
        matrix[cell] = m
        first = np.where(m.any(2), 1 + m.argmax(2), 0)
        new = grade_stage(cfg[cell], first, np.stack(diversity[cell]), w, k)
        previous = prioritize(prior[cell])
        prior[cell].extend(new)
        best = prioritize(prior[cell])[0]
        summary[cell] = {
            "previous_best": previous[0] if previous else None,
            "round_best": prioritize(new)[0],
            "best_so_far": best,
            "increment": best["objective"]
            - (previous[0]["objective"] if previous else 0.0),
            "all": new,
        }
        print("feedback", k + 1, cell, json.dumps(best, sort_keys=True), flush=True)
    commit(out / f"round-{k + 1}-feedback.json", summary)
    print(
        "Scored round",
        k + 1,
        "in",
        round(time.perf_counter() - fit_start, 1),
        "s",
        flush=True,
    )
    return matrix, meta


def finalists(history, hits, meta):
    result = {}
    for cell, rows in history.items():
        leaders = promote(rows)
        assert len({Recipe(**r["recipe"]) for r in rows}) == sum(BATCHES)
        # Optional calibrated ensemble: select complementary individual queries using
        # only fitting examples. Its 100 output lists have a separate score.
        m = np.concatenate([block[cell] for block in hits], axis=1)
        assert m.shape == (len(meta), sum(BATCHES), SCREEN)
        selected = greedy(
            m.reshape(len(meta), -1), [(t, n) for t, _, n in meta], max(BUDGETS)
        )
        ensemble = []
        for row in selected:
            c, j = divmod(row["index"], SCREEN)
            ensemble.append(
                {"recipe": rows[c]["recipe"], "query": j, "fit_gain": row["gain"]}
            )
        result[cell] = {
            "policies": {k: v.obj() for k, v in leaders.items()},
            "ensemble": ensemble,
        }
    return result


def test_cell(z, spec, decoder):
    grouped = {}
    keys = []
    for key, raw in spec["policies"].items():
        cfg = Recipe(**raw)
        if cfg not in grouped:
            grouped[cfg] = len(grouped)
        keys.append((key, grouped[cfg]))
    n = max(BUDGETS)
    main = evaluate(z, list(grouped), n, decoder, True)
    # Do not decode unused policies when assembling a diverse list.
    sub = {}
    indices = []
    for entry in spec["ensemble"]:
        cfg = Recipe(**entry["recipe"])
        sub.setdefault(cfg, len(sub))
        indices.append(sub[cfg] * SCREEN + entry["query"])
    combo = evaluate(z, list(sub), SCREEN, decoder, True, indices)
    output = {}
    for field, arr in main.items():
        per = arr.reshape(len(grouped), n, *arr.shape[1:])
        output[field] = np.stack([per[i] for _, i in keys] + [combo[field]])
    output["baseline"] = decode(z[-1], *decoder).cpu().numpy()
    output["names"] = np.array([k for k, _ in keys] + ["ensemble"])
    return output


def held_out(model, cases, params, policies, sig, directory):
    head, gain, maps, mask = params
    for i, case in enumerate(cases):
        path = directory / "test" / f"{i:03d}.npz"
        if path.exists():
            with np.load(path) as f:
                assert str(f["signature"]) == sig
            continue
        r = load(CAPTURE / model / f"{i:03d}.pt")
        assert all(case[k] == r[k] for k in case)
        src = states(r, model, maps, False)
        record = {
            "signature": sig,
            "item": r["item"],
            "task": r["task"],
            "tokens": r["ids"],
        }
        for cell in CELLS:
            result = test_cell(src[cell], policies[cell], (head, gain, mask))
            for field, value in result.items():
                record[cell + "_" + field] = value
        commit(path, record)
        del src
        if i % 10 == 0 or i + 1 == len(cases):
            print("test", model, i + 1, "/", len(cases), flush=True)


@torch.inference_mode()
def main(model):
    torch.set_float32_matmul_precision("highest")
    print(
        "starting", model, torch.cuda.get_device_name(), torch.__version__, flush=True
    )
    cases = json.loads((RUN / f"{model}.json").read_text())
    assert len(cases) == COUNT[model]
    heldout = {(c["task"], c["item"]) for c in cases}
    fit = [DATA / "fit" / model / f"{i:03d}.pt" for i in range(FIT[model])]
    assert all(p.exists() for p in fit)
    params = weights(model)
    expected = json.loads((BENCH / "vocabulary-mask.json").read_text())[model]
    assert set(expected) == set(params[-1].tolist())
    directory = DATA / "runs" / model
    out = OUT / model
    history = {cell: [] for cell in CELLS}
    hits = []
    ordered = None
    for k in range(len(BATCHES)):
        block, meta = stage(model, k, history, fit, params, directory, out, heldout)
        if ordered is not None:
            assert meta == ordered
        ordered = meta
        hits.append(block)
    policies = finalists(history, hits, ordered)
    # Canonical order also fixes the emitted method names across restarts.
    policies = json.loads(json.dumps(policies, sort_keys=True))
    sig = freeze(out / "frozen.json", policies)
    print("FROZEN BEFORE TEST", model, sig, flush=True)
    held_out(model, cases, params, policies, sig, directory)
    from summarize_attention import score

    score(model, directory / "test", out, BENCH, sig)
    print("finished", model, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
