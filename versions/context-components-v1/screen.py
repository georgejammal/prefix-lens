"""Decode a library once. The budget applies to each standalone method, not their union."""

import hashlib, json, sys, time
import numpy as np
import torch
from common import HERE, LAYERS, OLMO, OUT, STORE, ROOT, read, start, digest
from candidates import bank


def load_maps(kind):
    if kind == "gemma":
        path = STORE / "gemma.pt"
        with path.open("rb") as f:
            assert (
                hashlib.file_digest(f, "sha256").hexdigest()
                == "dcb23c8627b2ef94225f45550d792d7608bd96f6cf89aa8d1701bd6a4681277c"
            )
        maps = read(path)["J"]
    else:
        from workspace_lens.utils import load_lens_file

        path = (
            ROOT
            / "hf/hub/models--danorel--Olmo-3-7B-Instruct-jpp-lens/snapshots/fd8f1d4e89e32081c722442d784bda70bf15170e/Olmo-3-7B-Instruct_jpp_lens.pt"
        )
        maps = load_lens_file(str(path), hf_model_name=OLMO).jacobians_L_dict_FN
    n = LAYERS[kind]
    assert sorted(maps) == list(range(n))
    stack = torch.stack([maps[j].to("cuda", torch.float32) for j in range(n)])
    assert torch.isfinite(stack).all()
    return stack


def decoder(kind, device, rec):
    # Same RMSNorm arithmetic as the frozen model. Gemma uses an offset gain.
    if kind == "olmo":
        from transformers.models.olmo3.modeling_olmo3 import Olmo3RMSNorm as Norm
    else:
        from transformers.models.gemma3.modeling_gemma3 import Gemma3RMSNorm as Norm
    norm = Norm(len(rec["gain"]), eps=rec["eps"]).to(
        device=device, dtype=rec["gain"].dtype
    )
    norm.load_state_dict({"weight": rec["gain"]})
    return norm.eval(), rec["head"].to(device)


def score(norm, head, mask, x, labels, batch):
    # All output vectors were chosen before this point. Strict tie-aware rank.
    assert torch.isfinite(x).all()
    ids = [torch.tensor(v, device=x.device) for v in labels.values()]
    ranks = []
    for v in x.split(batch):
        valid = v.square().mean(1) > 1e-14
        logits = torch.nn.functional.linear(norm(v.to(head.dtype)), head)
        logits.index_fill_(1, mask, -torch.inf)
        best = torch.stack([logits.index_select(1, f).amax(1) for f in ids])
        r = torch.stack(
            [1 + (logits > b[:, None]).sum(1, dtype=torch.int32) for b in best], 1
        )
        r[~valid] = head.shape[0] + 1
        ranks.append(r)
        del logits
    return torch.cat(ranks)


def commit(path, **fields):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, **fields)
    tmp.replace(path)


@torch.no_grad()
def main(kind, wave):
    start()
    split = "dev" if wave.startswith("dev") else "test"
    meta = json.loads((OUT / kind / "manifest.json").read_text())
    cases = meta[split]
    n = LAYERS[kind]
    dec = read(STORE / kind / "decoder.pt")
    norm, head = decoder(kind, "cuda", dec)
    mask = torch.tensor(meta["mask"], device="cuda", dtype=torch.long)
    maps = load_maps(kind)
    assert maps.shape == (n, head.size(1), head.size(1))
    files = ["screen.py", "candidates.py"]
    if wave != "dev1":
        from second import design

        files += ["second.py"]
    if split == "test":
        files += ["final.json"]
        selected = json.loads((HERE / "final.json").read_text())[kind]
    sig = digest(*files)
    dest = OUT / kind / wave
    dest.mkdir(exist_ok=True, parents=True)
    t = time.monotonic()
    print("READY", kind, wave, len(cases), head.shape, maps.shape, sig)
    for i, case in enumerate(cases):
        path = dest / f"{i:03d}.npz"
        if path.exists():
            with np.load(path) as z:
                assert z["signature"].item() == sig
            continue
        rec = read(STORE / kind / split / f"{i:03d}.pt")
        assert (
            rec["signature"] == dec["signature"]
            and rec["ids"] == case["ids"]
            and rec["index"] == i
        )
        src = rec["data"].cuda()
        base = bank(src, rec["names"], maps)
        if wave == "dev1":
            reps = base
        else:
            extra = design(base, src, rec["names"], maps)
            if split == "test":
                union = {**base, **extra}
                reps = {k: union[k] for k in selected}
            else:
                reps = extra
        names = list(reps)
        x = torch.stack(list(reps.values()))
        assert x.shape == (len(names), n, head.size(1)) and len(names) == len(
            set(names)
        )
        ranks = score(
            norm,
            head,
            mask,
            x.flatten(0, 1),
            case["labels"],
            384 if kind == "gemma" else 512,
        )
        ranks = ranks.view(len(names), n, -1)
        commit(
            path,
            ranks=ranks.cpu().numpy(),
            names=names,
            signature=sig,
            item=case["item"],
            task=case["task"],
            index=i,
            targets=list(case["labels"]),
            min_cos=rec["min_cos"],
            norms=x.float().norm(dim=2).cpu().numpy().astype(np.float32),
        )
        if i in (0, 1) or (i + 1) % 10 == 0 or i + 1 == len(cases):
            print(
                "SAVED",
                kind,
                wave,
                i + 1,
                len(cases),
                ranks.shape,
                round(time.monotonic() - t, 2),
            )
        del base, reps, x, ranks
    print("COMPLETE", kind, wave, torch.cuda.max_memory_allocated() / 1e9)


if __name__ == "__main__":
    main(*sys.argv[1:])
