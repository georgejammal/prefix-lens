"""Collect fitting ranks across the entire 31 x 32 candidate bank on the development split only."""

import time, sys, json
from pathlib import Path
import torch, numpy as np
from common import ROOT, OUT, save
from paths import initialize
from screen import load_maps, score, commit
from representation import extract, representations, signature

DEST = ROOT / "results" / "concept-routing-v1"
SPLIT = OUT / "olmo" / "manifest.json"
HERE = Path(__file__).resolve().parent


def sha():
    return signature(
        HERE / "train.py",
        HERE / "representation.py",
        SPLIT,
        HERE.parent / "context-components-v1/screen.py",
    )


def decode(m, mask, x, labels):
    shape = x.shape
    return score(
        m._final_norm, m._lm_head.weight, mask, x.reshape(-1, shape[-1]), labels, 256
    ).view(*shape[:-1], -1)


@torch.no_grad()
def main():
    meta = json.loads(SPLIT.read_text())
    cases = meta["dev"]
    assert len(cases) == 54 and sum(len(c["labels"]) for c in cases) == 66
    assert not any(
        set(ids) & set(c["ids"]) for c in cases for ids in c["labels"].values()
    )
    print("FIT ONLY", len(cases), sha())
    folder = DEST / "fit"
    folder.mkdir(parents=True, exist_ok=True)
    m = initialize()
    device = m.input_device
    M = load_maps("olmo")
    mask = torch.tensor(meta["mask"], device=device)
    tic = time.monotonic()
    sig = sha()
    for i, c in enumerate(cases):
        dst = folder / f"{i:03d}.npz"
        if dst.is_file():
            with np.load(dst) as z:
                assert z["signature"].item() == sig and z["item"].item() == c["item"]
            continue
        h, x, d, ck, attention = extract(m, torch.tensor([c["ids"]], device=device), 31)
        arms = representations(h, x, d, M)
        ranks = {
            k: decode(m, mask, v, c["labels"]).cpu().numpy() for k, v in arms.items()
        }
        assert ranks["mapped_pair"].shape == (31, 32, 2, len(c["labels"]))
        commit(
            dst,
            signature=sig,
            item=c["item"],
            task=c["task"],
            index=i,
            targets=list(c["labels"]),
            state=h.cpu().numpy(),
            min_cos=ck.cpu().numpy(),
            strength=attention.cpu().numpy(),
            impact=arms["mapped_pair"][:, :, 0].norm(dim=-1).cpu().numpy(),
            **ranks,
        )
        if i < 2 or (i + 1) % 10 == 0 or i == len(cases) - 1:
            print("SAVED FIT", i + 1, ck.tolist(), round(time.monotonic() - tic, 2))
        del arms, h, x, d
    print("COMPLETE", torch.cuda.max_memory_allocated() / 1e9)


if __name__ == "__main__":
    main()
