"""One GPU worker per model/method. Save once, then score all nested budgets offline."""

import hashlib
import json
import os
import socket
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from methods import (
    ARMS,
    BUDGETS,
    METHODS,
    bank,
    decode,
    greedy,
    predict,
    project,
    reciprocal,
)
from score import weights
from settings import CAPTURE, COUNT, REV, ROOT, RUN, STORAGE, N, schedules

HERE = Path(__file__).resolve().parent
DATA = STORAGE / "blind-prefix-v1"
OUT = ROOT / "results" / "blind-prefix-v1"


def load(path):
    return torch.load(path, map_location="cpu", mmap=True, weights_only=True)


def commit(path, **arrays):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **arrays)
    tmp.replace(path)


def freeze(kind, layers, model, cases, directory):
    """Build a single recipe order on the fit split. Hold it fixed across masks."""
    head, gain, maps, mask = model
    candidates = bank() + bank(True)
    labels = []
    hits = []
    fit_keys = set()
    heldout = {(c["task"], c["item"]) for c in cases}
    count = {"qwen": 80, "olmo": 54}[kind]
    for i in range(count):
        r = load(DATA / "fit" / kind / f"{i:03d}.pt")
        key = r["task"], r["item"]
        assert key not in heldout and key not in fit_keys
        fit_keys.add(key)
        assert r["revision"] == REV[kind] and r["layers"] == layers
        dest = directory / "calibration" / f"{i:03d}.npz"
        if not dest.exists():
            z = project(r["states"].to("cuda", torch.float32), maps, layers)
            ids, _ = predict(z, head, gain, mask, candidates, "prefix")
            commit(dest, ids=ids.cpu().numpy(), key=json.dumps(key))
        with np.load(dest) as f:
            assert tuple(json.loads(str(f["key"]))) == key
            top = f["ids"]
        for forms in r["labels"].values():
            labels.append((r["task"], len(r["labels"])))
            hits.append(np.isin(top, forms).any(1))
        if i % 10 == 0:
            print("fit", kind, i + 1, "/", count, flush=True)
    history = greedy(np.stack(hits), labels, max(BUDGETS))
    recipes = [candidates[row["index"]] for row in history]
    return recipes, {
        "fit_order": history,
        "fit_keys": sorted(fit_keys),
        "fit_mask": "prefix",
        "candidate_bank": candidates,
    }


@torch.inference_mode()
def main(kind, method):
    torch.set_float32_matmul_precision("highest")
    assert kind in COUNT and method in METHODS
    layers = schedules(N[kind])["seven"]
    cases = json.loads((RUN / f"{kind}.json").read_text())
    assert len(cases) == COUNT[kind]
    out = OUT / kind / method
    out.mkdir(exist_ok=True, parents=True)
    directory = DATA / "predictions" / kind / method
    print("Loading J++", kind, method, torch.cuda.get_device_name(), flush=True)
    head, gain, maps, mask = weights(kind)
    maps = {d: maps[d] for d in layers}
    if method == "coverage":
        recipes, details = freeze(
            kind, layers, (head, gain, maps, mask), cases, directory
        )
    else:
        recipes, details = bank()[: max(BUDGETS)], {}
    # Publish a frozen recipe order before opening held-out activation files.
    config = dict(
        model=kind,
        method=method,
        revision=REV[kind],
        layers=layers,
        arms=ARMS,
        recipes=recipes,
        budgets=BUDGETS,
        **details,
    )
    signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    config["signature"] = signature
    manifest = out / "frozen.json"
    content = json.dumps(config, indent=2, sort_keys=True)
    if manifest.exists():
        assert manifest.read_text() == content
    else:
        tmp = manifest.with_suffix(".tmp")
        tmp.write_text(content)
        tmp.replace(manifest)
    print("Frozen", method, kind, len(recipes), signature, flush=True)
    for i, case in enumerate(cases):
        dest = directory / f"{i:03d}.npz"
        if dest.exists():
            with np.load(dest) as f:
                assert json.loads(str(f["meta"]))["signature"] == signature
            continue
        r = load(CAPTURE / kind / f"{i:03d}.pt")
        assert r["revision"] == REV[kind] and r["layers"] == list(range(N[kind]))
        assert all(r[k] == v for k, v in case.items())
        assert r["past"].size(1) + 1 == len(r["ids"]) == case["length"]
        blocks = torch.cat((r["past"][layers], r["current"][layers, None]), 1)
        blocks = blocks.to(device="cuda", dtype=torch.float32)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        z = project(blocks, maps, layers)
        assert torch.isfinite(z).all()
        base = decode(z[-1], head, gain, mask)
        rr = reciprocal(z, head, gain, mask) if method == "rrf" else None
        arrays = {"base": base.cpu().numpy()}
        for arm in ARMS:
            ids, alpha = predict(z, head, gain, mask, recipes, arm, rr)
            arrays[arm] = ids.cpu().numpy()
            arrays[arm + "_weights"] = alpha.cpu().numpy()
            assert np.allclose(arrays[arm + "_weights"].sum(1), 1.0, atol=2e-6)
            if method == "attention":
                # Separate centered-similarity sensitivity, never unioned with the primary.
                ids, alt = predict(z, head, gain, mask, bank(True)[: len(recipes)], arm)
                arrays["centered_" + arm] = ids.cpu().numpy()
                arrays["centered_" + arm + "_weights"] = alt.cpu().numpy()
        del rr
        torch.cuda.synchronize()
        meta = dict(
            **case,
            ids=r["ids"],
            layers=layers,
            model=kind,
            method=method,
            signature=signature,
            revision=REV[kind],
            seconds=perf_counter() - start,
            gpu=torch.cuda.get_device_name(),
            host=socket.gethostname(),
            job=os.getenv("SLURM_JOB_ID"),
            peak_bytes=torch.cuda.max_memory_allocated(),
        )
        commit(dest, meta=json.dumps(meta), **arrays)
        if i % 10 == 0 or i + 1 == len(cases):
            print(
                "predicted",
                kind,
                method,
                i + 1,
                "/",
                len(cases),
                round(meta["seconds"], 3),
                "s",
                flush=True,
            )
    assert all((directory / f"{i:03d}.npz").exists() for i in range(len(cases)))
    print("Finished", kind, method, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
