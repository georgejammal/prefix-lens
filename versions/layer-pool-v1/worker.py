"""One readout per layer. Reuse the exact development design matrices from general-pool-v1."""

import faulthandler, hashlib, json, time
from pathlib import Path
import numpy as np
import torch
from main import (
    ROOT,
    META,
    SRC,
    check_split,
    contrasts,
    fit,
    features,
    ranks,
    signature,
    initialize,
    load_maps,
    commit,
    arithmetic_labels,
    all_non_semantic_token_ids,
    candidate_token_ids,
    ORDER_OPS_SYNONYMS,
    next_token_matches_target,
)

HERE = Path(__file__).resolve().parent
OUT = ROOT / "results" / HERE.name
PARENT = ROOT / "general-pool-v1/main.py"
FIT = ROOT / "results/general-pool-v1"
SPLIT = ROOT / "results/R1/Olmo-3-7B-Instruct/split.csv"
LAYERS = 31
ANCHORS = np.arange(4, 29, 4)


# Fit independent coefficients for each layer. The seven-layer and 31-layer variants
# share fits for common layers.


def fit_layers(D, mass, L):
    # Columns are L states followed by L contiguous groups of H head contributions.
    heads = D[:, L:].reshape(len(D), L, -1)
    rows = [fit(np.column_stack((D[:, j], heads[:, j])), mass, L=1) for j in range(L)]
    return {k: np.stack([r[k] for r in rows]) for k in ("att", "both")}


def calibration(meta, cache, expected):
    ds = []
    ws = []
    for i, (c, (_, mass)) in enumerate(
        zip(meta["dev"], contrasts(meta["dev"]), strict=True)
    ):
        with np.load(cache / f"fit-{i:03}.npz") as f:
            assert (
                str(f["sig"]) == expected
                and str(f["item"]) == c["item"]
                and f["check"] > 0.98
            )
            assert f["D"].shape == (len(c["labels"]), 1023)
            ds.append(f["D"])
            ws.extend([mass] * len(c["labels"]))
    D = np.vstack(ds)
    assert D.shape == (66, 1023) and np.isclose(sum(ws), 1)
    return fit_layers(D, np.array(ws), LAYERS), ws


def pool(X, w):
    L, H = w["att"].shape
    state = X[:L]
    head = X[L:].reshape(L, H, -1)
    att = torch.bmm(w["att"][:, None], head).squeeze(1)
    both = torch.bmm(w["both"][:, None, 1:], head).squeeze(1) + w["both"][:, :1] * state
    return att, both


@torch.no_grad()
def run():
    t = time.monotonic()
    faulthandler.dump_traceback_later(600, repeat=True)
    OUT.mkdir(parents=True, exist_ok=True)
    meta = json.loads(META.read_text())
    check_split(meta, SPLIT)
    prev = signature(PARENT, META, SPLIT, ROOT / "live-kv-v1/reader.py")
    weights, mass = calibration(meta, FIT, prev)
    assert weights["att"].shape == (31, 32) and weights["both"].shape == (31, 33)
    frozen = hashlib.sha256(
        weights["att"].tobytes() + weights["both"].tobytes()
    ).hexdigest()
    print("FROZEN", frozen, "from 54 prompts and 66 targets", time.monotonic() - t)
    # Only now reference arithmetic; include the input files in the resume signature.
    sig = signature(
        HERE / "worker.py",
        PARENT,
        META,
        SPLIT,
        ROOT / "live-kv-v1/reader.py",
        SRC / "official.json",
        SRC / "contrast.json",
    )
    commit(
        OUT / "weights.npz",
        sig=sig,
        prev=prev,
        mass=mass,
        anchors=ANCHORS,
        frozen=frozen,
        **weights,
    )
    m = initialize()
    M = load_maps("olmo")
    w = {
        k: torch.as_tensor(v, dtype=torch.float32, device=M.device)
        for k, v in weights.items()
    }
    tok = m.tokenizer
    spare = {
        i
        for s in ORDER_OPS_SYNONYMS
        for i in candidate_token_ids(tok, s, expand_order_ops_synonyms=True)
    }
    am = sorted(all_non_semantic_token_ids(tok, m._lm_head.weight.shape[0]) - spare)
    assert len(am) == 6986
    for split, n in [("test", 227), ("official", 55), ("contrast", 80)]:
        cases = (
            meta["test"]
            if split == "test"
            else json.loads((SRC / f"{split}.json").read_text())
        )
        assert len(cases) == n
        mask = torch.tensor(meta["mask"] if split == "test" else am, device=M.device)
        for i, c in enumerate(cases):
            path = OUT / f"{split}-{i:03}.npz"
            item = c.get("item", c.get("name"))
            if path.exists():
                with np.load(path) as z:
                    assert (
                        str(z["item"]) == item
                        and str(z["sig"]) == sig
                        and str(z["frozen"]) == frozen
                    )
                continue
            ids = (
                torch.tensor([c["ids"]], device=M.device)
                if split == "test"
                else m.encode(c["prompt"])
            )
            X, z, final, check = features(m, M, ids)
            att, both = pool(X, w)
            # Each source uses only its own layer. The seven-layer setting is an exact subset.
            logits = m.unembed(torch.cat([att, both, z]))
            assert torch.isfinite(logits).all()
            logits.index_fill_(1, mask, -torch.inf)
            top = logits.topk(10).indices.reshape(3, 31, 10)
            extra = {}
            if split == "test":
                labels = list(c["labels"].values())
            else:
                labels = arithmetic_labels(tok, c)
                pred = tok.decode([int(m.unembed(final).argmax())])
                extra = dict(
                    pred=pred,
                    exact=pred.strip() == c["target"].strip(),
                    correct=next_token_matches_target(pred, c["target"]),
                )
            commit(
                path,
                sig=sig,
                frozen=frozen,
                item=item,
                ids=ids[0].tolist(),
                check=check.item(),
                top=top.cpu().numpy(),
                ranks=ranks(logits, labels).reshape(3, 31, len(labels)),
                **extra,
            )
            if i == 0 or (i + 1) % 25 == 0 or (i + 1) == n:
                print("SAVED", split, i + 1, round(time.monotonic() - t, 1))
    print("COMPLETE", torch.cuda.max_memory_allocated() / 1e9, time.monotonic() - t)


if __name__ == "__main__":
    run()
