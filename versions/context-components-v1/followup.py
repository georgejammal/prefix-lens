"""Complete a second screening round, freeze each two-stream method, then score the test split."""

import sys, time, json, hashlib
import torch, numpy as np
import review
from common import OUT, STORE, LAYERS, read, start, save, digest
from candidates import bank
from second import design
from selection import shortlist, freeze
from screen import decoder, load_maps, score, commit


def fixed(path, content):
    if path.exists():
        assert json.loads(path.read_text()) == content, "Incompatible frozen selection"
    else:
        save(path, content)


@torch.no_grad()
def main(kind):
    start()
    review.OUT = OUT
    manifest = json.loads((OUT / kind / "manifest.json").read_text())
    dev = review.Study(kind, ["dev1"])
    src = shortlist(dev)
    fixed(OUT / kind / "source_choice.json", src)
    print("SOURCE CHOICE", src)
    sig = digest(
        "common.py",
        "collect.py",
        "features.py",
        "candidates.py",
        "second.py",
        "screen.py",
        "selection.py",
        "followup.py",
        "review.py",
    )
    dec = read(STORE / kind / "decoder.pt")
    norm, head = decoder(kind, "cuda", dec)
    mask = torch.tensor(manifest["mask"], device="cuda", dtype=torch.long)
    maps = load_maps(kind)
    n = LAYERS[kind]
    assert maps.shape == (n, head.size(1), head.size(1))
    t = time.monotonic()
    for split, wave in [("dev", "dev2"), ("test", "confirm")]:
        if split == "test":
            study = review.Study(kind, ["dev1", "dev2"])
            arms = freeze(study)
            fixed(OUT / kind / "frozen.json", dict(arms=arms, signature=sig))
            print("FROZEN", kind, arms)
            selected = list(
                dict.fromkeys(x for choice in arms.values() for x in choice)
            )
        dest = OUT / kind / wave
        dest.mkdir(exist_ok=True, parents=True)
        cases = manifest[split]
        for i, case in enumerate(cases):
            path = dest / f"{i:03d}.npz"
            if path.exists():
                with np.load(path) as z:
                    assert (
                        z["signature"].item() == sig and str(z["item"]) == case["item"]
                    )
                continue
            rec = read(STORE / kind / split / f"{i:03d}.pt")
            assert (
                rec["signature"] == dec["signature"]
                and rec["ids"] == case["ids"]
                and rec["index"] == i
            )
            base = bank(rec["data"].cuda(), rec["names"], maps)
            extra = design(base, src)
            if split == "test":
                pool = {**base, **extra}
                reps = {k: pool[k] for k in selected}
                del pool
            else:
                reps = extra
            names = list(reps)
            x = torch.stack(list(reps.values()))
            assert x.shape == (len(names), n, head.size(1)) and len(set(names)) == len(
                names
            )
            r = score(
                norm,
                head,
                mask,
                x.flatten(0, 1),
                case["labels"],
                384 if kind == "gemma" else 512,
            )
            r = r.view(len(names), n, -1)
            commit(
                path,
                ranks=r.cpu().numpy(),
                names=names,
                signature=sig,
                item=case["item"],
                task=case["task"],
                index=i,
                targets=list(case["labels"]),
                min_cos=rec["min_cos"],
                norms=x.float().norm(dim=2).cpu().numpy(),
            )
            if i in (0, 1) or (i + 1) % 20 == 0 or i + 1 == len(cases):
                print(
                    "SAVED",
                    kind,
                    wave,
                    i + 1,
                    len(cases),
                    r.shape,
                    round(time.monotonic() - t, 2),
                )
            del base, reps, x, r, extra
    print("COMPLETE", kind, "GB", torch.cuda.max_memory_allocated() / 1e9)


if __name__ == "__main__":
    main(sys.argv[1])
