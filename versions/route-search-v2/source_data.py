"""Read only the prescribed visible prefix. Keep scoring labels out of the readout."""

import torch
from settings import ROOT, STORAGE, N, COUNT, CAPTURE, REV
from study import load, commit, freeze, FIT, BENCH, DATA

__all__ = [
    "BENCH",
    "COUNT",
    "FIT",
    "REV",
    "ROOT",
    "STORAGE",
    "commit",
    "freeze",
    "load",
    "raw",
    "cache",
    "save_pt",
    "SAVE",
    "OUT",
]

SAVE = STORAGE / "route-search-v2"
OUT = ROOT / "results" / "route-search-v2"


def raw(m, fit, i):
    folder = DATA / "fit" if fit else CAPTURE
    r = load(folder / m / f"{i:03d}.pt")
    assert r["revision"] == REV[m] and r["layers"] == list(range(N[m]))
    if fit:
        assert r["overlap"] > 0.95
        x = r["states"]
    else:
        x = torch.cat([r["past"], r["current"][:, None]], 1)
    assert x.shape[:2] == (N[m], len(r["ids"])) and len(r["ids"]) >= 2
    return x, r


def save_pt(path, obj):
    import os

    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def cache(m, fit, i):
    return SAVE / "native" / m / ("fit" if fit else "test") / f"{i:03d}.pt"
