"""Freeze head selection, then evaluate on held-out prompts. Score a shared vector only once."""

import sys, time, json
import torch, numpy as np
from common import ROOT, STORE, start, read
from paths import initialize
from screen import load_maps, commit
from representation import representations, extract, signature
from train import decode, HERE, DEST, SPLIT
from select_heads import fit


def setup(name, folder, meta, blocks):
    if name == "olmo":
        m = initialize()
        M = load_maps(name)
        mask = torch.tensor(meta["mask"], device=m.input_device, dtype=torch.long)

        def fetch(i, ids):
            return extract(m, torch.tensor([ids], device=m.input_device), 31)
    else:
        start()
        sys.path.insert(0, str(ROOT / "qwen-sweep-v3"))
        from run import params

        m, M, mask = params()
        assert set(mask.tolist()) == set(meta["mask"])
        cfg = json.loads((folder / "cache.json").read_text())
        cache = STORE.parent / "concept-routing-v1/qwen" / cfg["signature"]
        assert cfg["positions"] == 329

        def fetch(i, ids):
            rec = read(cache / f"{i:03d}.pt")
            assert (
                rec["index"] == i
                and rec["ids"] == ids
                and rec["signature"] == cfg["signature"]
            )
            return tuple(
                rec[k].cuda().float()
                for k in ("state", "att", "mlp", "min_cos", "strength")
            )

    assert M.size(0) == (63 if name == "qwen" else 31)
    return m, M, mask, fetch


def field(name):
    if name in ("native_pair", "native_mix"):
        return name
    return "mapped_mix" if name.endswith("mix") else "mapped_pair"


def evaluate(m, mask, reps, orders, labels):
    out = {}
    for key in ["mapped_state", "native_state"]:
        out[key] = decode(m, mask, reps[key], labels).cpu().numpy()
    for key in ["native_pair", "native_mix", "mapped_mix", "mapped_pair"]:
        group = {k: a for k, a in orders.items() if field(k) == key}
        unique = np.unique(np.concatenate(list(group.values())))
        mat = reps[key].flatten(0, 1)[torch.tensor(unique, device=mask.device)]
        ranks = decode(m, mask, mat, labels).cpu().numpy()
        out["union_" + key] = np.array(len(unique))
        for arm, index in group.items():
            assert len(index) == len(np.unique(index))
            out["id_" + arm] = np.asarray(index, np.int16)
            out[arm] = ranks[np.searchsorted(unique, index)]
            assert np.prod(out[arm].shape[:-1]) <= 64
    return out


@torch.no_grad()
def main(name):
    torch.set_num_threads(2)
    folder = DEST if name == "olmo" else DEST / "qwen"
    manifest = SPLIT if name == "olmo" else folder / "manifest.json"
    meta = json.loads(manifest.read_text())
    blocks = meta.get("blocks", list(range(31)))
    assert blocks == (list(range(31)) if name == "olmo" else list(range(3, 63, 4)))
    assert (len(meta["dev"]), len(meta["test"])) == (
        (54, 227) if name == "olmo" else (80, 329)
    )
    assert not {(r["task"], r["item"]) for r in meta["dev"]} & {
        (r["task"], r["item"]) for r in meta["test"]
    }
    assign, selector = fit(folder, meta["dev"], blocks)
    sig = signature(
        HERE / "verify_run.py",
        HERE / "representation.py",
        HERE / "train.py",
        HERE / "select_heads.py",
        HERE.parent / "context-components-v1/screen.py",
        folder / "selector.npz",
        manifest,
    )
    out = folder / "eval"
    out.mkdir(exist_ok=True)
    print("START HELD-OUT", name, sig)
    m, M, mask, fetch = setup(name, folder, meta, blocks)
    maps = M if name == "olmo" else M[blocks]
    t = time.monotonic()
    for i, case in enumerate(meta["test"]):
        path = out / f"{i:03d}.npz"
        if path.exists():
            with np.load(path) as z:
                assert str(z["signature"]) == sig
            continue
        h, c, d, ck, strength = fetch(i, case["ids"])
        assert ck.min() > 0.98 and h.size(0) == len(M)
        reps = representations(h[blocks], c, d, maps)
        if name == "qwen":
            reps["native_state"] = h
            reps["mapped_state"] = (h[:, None] @ M.transpose(1, 2)).squeeze(1)
        context = assign(h.cpu())
        impact = reps["mapped_pair"][:, :, 0].norm(dim=-1)
        orders = selector.select(
            context, strength.cpu().numpy(), impact.cpu().numpy(), i
        )
        assert np.all(np.array(blocks)[orders["early"] // selector.H] < 5)
        # Only the scorer receives the expected concepts.
        ranks = evaluate(m, mask, reps, orders, case["labels"])
        commit(
            path,
            signature=sig,
            task=case["task"],
            item=case["item"],
            index=i,
            targets=list(case["labels"]),
            context=context,
            min_cos=ck.cpu().numpy(),
            **ranks,
        )
        if i in (0, 1) or (i + 1) % 25 == 0 or i + 1 == len(meta["test"]):
            print("SAVED", i + 1, ck.tolist(), round(time.monotonic() - t, 1))
        del h, c, d, ck, reps
    print("COMPLETE", name, torch.cuda.max_memory_allocated() / 1e9)
