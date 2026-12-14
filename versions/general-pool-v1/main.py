"""Fit two fixed one-list OLMo readers using only the five calibration tasks."""

import hashlib, json, csv, time, faulthandler
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from common import ROOT
from paths import initialize
from screen import load_maps, commit
from reader import Capture, rms
from lens_evals.eval_utils import (
    candidate_token_ids,
    all_non_semantic_token_ids,
    ORDER_OPS_SYNONYMS,
    next_token_matches_target,
)

HERE = Path(__file__).resolve().parent
OUT = ROOT / "results" / HERE.name
META = ROOT / "results/context-components-v1/olmo/manifest.json"
SRC = ROOT / "arith-route-v1"
TASKS = ("multihop", "multilingual", "typo", "association", "poetry")


# Pool all components into a single list with task-balanced ridge regression on general
# prompts.


def signature(*files):
    return hashlib.sha256(b"".join(f.read_bytes() for f in files)).hexdigest()


def check_split(meta, splitfile):
    rows = list(csv.DictReader(splitfile.open()))
    for split, part, n, nt in [("dev", "fit", 54, 66), ("test", "held-out", 227, 286)]:
        cases = meta[split]
        expected = {(r["eval"], r["item"]) for r in rows if r["split"] == part}
        assert {(c["task"], c["item"]) for c in cases} == expected
        assert set(c["task"] for c in cases) == set(TASKS)
        assert (
            len(cases) == len(expected) == n
            and sum(len(c["labels"]) for c in cases) == nt
        )
        assert not any(
            set(v) & set(meta["mask"]) for c in cases for v in c["labels"].values()
        )
    assert not set(tuple(c["ids"]) for c in meta["dev"]) & set(
        tuple(c["ids"]) for c in meta["test"]
    )


def contrasts(cases):
    """One training row per target. No other valid target of this prompt can be a decoy."""
    counts = Counter(c["task"] for c in cases)
    designs = []
    for c in cases:
        valid = set(sum(c["labels"].values(), []))
        pool = sorted(
            {
                tuple(sorted(ids))
                for o in cases
                if o["task"] == c["task"]
                for ids in o["labels"].values()
                if not valid.intersection(ids)
            }
        )
        assert pool and not valid.intersection(c["ids"])
        weight = 1 / (len(counts) * counts[c["task"]] * len(c["labels"]))
        designs.append((pool, weight))
    return designs


def features(m, M, ids):
    """Capture the last query and actual keys/values. No extra feedforward calls."""
    L = len(M)
    with Capture(m, list(range(L + 1)), list(range(L))).hooks() as cap:
        m.forward(ids)
    h = torch.cat([cap.states[j] for j in range(L)]).float()
    cs, checks = [], []
    for j, b in enumerate(m.layers[:L]):
        q, k, v = cap.qkv[j]
        assert (
            q.shape[0] == k.shape[0]
            and k.shape == v.shape
            and k.shape[1] == ids.shape[1]
        )
        assert (
            not b.self_attn.sliding_window or b.self_attn.sliding_window >= ids.shape[1]
        )
        H, T, D = v.shape
        p = ((q.float() @ k.float().transpose(-2, -1)) * b.self_attn.scaling).softmax(
            -1
        )
        vals = torch.stack(
            [(p @ v.float()).squeeze(1), (p[:, :, :-1] @ v[:, :-1].float()).squeeze(1)]
        )
        a = b.self_attn.o_proj
        assert a.bias is None
        full, past = (
            torch.einsum("xhd,ohd->xho", vals.to(v.dtype), a.weight.view(-1, H, D))
            .float()
            .unbind()
        )
        raw = cap.raw[j].float()
        checks.append(F.cosine_similarity(full.sum(0), raw, dim=0))
        norm = b.post_attention_layernorm
        scale = (
            norm.weight.float() * (raw.square().mean() + norm.variance_epsilon).rsqrt()
        )
        cs.append(past * scale)
    check = torch.stack(checks).min()
    assert check > 0.98
    z = (h[:, None] @ M.transpose(1, 2)).squeeze(1)
    a = torch.stack(cs) @ M.transpose(1, 2)
    return torch.cat([rms(z), rms(a.flatten(0, 1))]), z, cap.states[L], check


def margins(m, X, positive, negative):
    # Give each concept equal weight independent of how many spelling variants it has.
    head = m._lm_head.weight

    def average(ids):
        return head[list(ids)].float().mean(0)

    pos = torch.stack([average(ids) for ids in positive])
    neg = torch.stack([average(ids) for ids in negative]).mean(0)
    return ((pos - neg) * m._final_norm.weight.float()) @ X.T


def fit(D, weights, L=31):
    """Signed ridge regression with the same mean Gram diagonal penalty as arithmetic."""
    s = np.sqrt(weights * len(weights))
    result = {}
    for key, start in [("att", L), ("both", 0)]:
        X = D[:, start:].astype(np.float64) * s[:, None]
        G = X @ X.T
        w = X.T @ np.linalg.solve(G + np.eye(len(G)) * np.trace(G) / len(G), s)
        result[key] = w / np.linalg.norm(w)
        assert np.isfinite(result[key]).all()
    return result


def predict(m, X, z, weights, mask):
    a = weights["att"] @ X[len(z) :]
    both = weights["both"] @ X
    logits = m.unembed(torch.cat((a[None], both[None], z)))
    assert torch.isfinite(logits).all()
    logits.index_fill_(1, mask, -torch.inf)
    return logits


def ranks(logits, labels):
    high = torch.stack([logits[:, v].amax(1) for v in labels], 1)
    assert high.isfinite().all()
    r = torch.stack(
        [1 + (logits > col[:, None]).sum(1, dtype=torch.int32) for col in high.T], 1
    )
    return r.cpu().numpy()


def arithmetic_labels(tok, c):
    y, op = c["intermediates"]
    labels = [
        candidate_token_ids(tok, x, expand_order_ops_synonyms=True)
        for x in (y, c["foil"], op, c["opfoil"])
    ]
    digits = [tok(x, add_special_tokens=False).input_ids for x in (y, c["foil"])]
    assert all(labels) and all(len(x) == 1 for x in digits)
    return labels + digits


@torch.no_grad()
def main():
    t = time.monotonic()
    faulthandler.dump_traceback_later(360, repeat=True)
    OUT.mkdir(exist_ok=True, parents=True)
    split = ROOT / "results/R1/Olmo-3-7B-Instruct/split.csv"
    meta = json.loads(META.read_text())
    check_split(meta, split)
    dev = meta["dev"]
    design = contrasts(dev)
    sig = signature(HERE / "main.py", META, split, ROOT / "live-kv-v1/reader.py")
    print("CALIBRATION", sig, Counter(c["task"] for c in dev))
    m = initialize()
    M = load_maps("olmo")
    device = M.device
    ds, ws = [], []
    for i, (c, (neg, weight)) in enumerate(zip(dev, design, strict=True)):
        f = OUT / f"fit-{i:03}.npz"
        if not f.exists():
            X, _, _, check = features(m, M, torch.tensor([c["ids"]], device=device))
            D = margins(m, X, c["labels"].values(), neg)
            commit(f, sig=sig, item=c["item"], check=check.item(), D=D.cpu().numpy())
        with np.load(f) as z:
            assert str(z["sig"]) == sig and str(z["item"]) == c["item"]
            ds.append(z["D"])
            ws.extend([weight] * len(c["labels"]))
        if (i + 1) % 10 == 0:
            print("FIT", i + 1, time.monotonic() - t)
    D = np.vstack(ds)
    assert D.shape == (66, 1023) and np.isclose(sum(ws), 1)
    weights = fit(D, np.array(ws))
    commit(OUT / "weights.npz", sig=sig, mass=ws, **weights)
    w = {
        k: torch.as_tensor(v, dtype=torch.float32, device=device)
        for k, v in weights.items()
    }
    frozen = hashlib.sha256(b"".join(x.tobytes() for x in weights.values())).hexdigest()
    print("FROZEN", frozen, time.monotonic() - t)
    # Arithmetic inputs are opened only after fitting is complete.
    tok = m.tokenizer
    spare = {
        i
        for s in ORDER_OPS_SYNONYMS
        for i in candidate_token_ids(tok, s, expand_order_ops_synonyms=True)
    }
    arithmask = sorted(
        all_non_semantic_token_ids(tok, m._lm_head.weight.shape[0]) - spare
    )
    assert len(arithmask) == 6986
    for name in ["test", "official", "contrast"]:
        cases = (
            meta["test"]
            if name == "test"
            else json.loads((SRC / f"{name}.json").read_text())
        )
        mask = torch.tensor(
            meta["mask"] if name == "test" else arithmask, device=device
        )
        assert len(cases) == dict(test=227, official=55, contrast=80)[name]
        for i, c in enumerate(cases):
            path = OUT / f"{name}-{i:03}.npz"
            item = c["item"] if name == "test" else c["name"]
            if path.exists():
                with np.load(path) as z:
                    assert (
                        str(z["sig"]) == sig
                        and str(z["frozen"]) == frozen
                        and str(z["item"]) == item
                    )
                continue
            ids = (
                torch.tensor([c["ids"]], device=device)
                if name == "test"
                else m.encode(c["prompt"])
            )
            X, z, final, check = features(m, M, ids)
            logits = predict(m, X, z, w, mask)
            top = logits.topk(10).indices
            # Only the scorer below this line sees test targets.
            extra = {}
            if name == "test":
                labels = list(c["labels"].values())
            else:
                labels = arithmetic_labels(tok, c)
                pred = tok.decode([int(m.unembed(final).argmax())])
                extra = dict(
                    pred=pred,
                    correct=next_token_matches_target(pred, c["target"]),
                    exact=pred.strip() == c["target"].strip(),
                )
            commit(
                path,
                sig=sig,
                frozen=frozen,
                item=item,
                ids=ids[0].tolist(),
                check=check.item(),
                ranks=ranks(logits, labels),
                top=top.cpu().numpy(),
                **extra,
            )
            if i == 0 or (i + 1) % 25 == 0 or i + 1 == len(cases):
                print("SAVED", name, i + 1, time.monotonic() - t)
    print("COMPLETE", torch.cuda.max_memory_allocated() / 1e9, time.monotonic() - t)


if __name__ == "__main__":
    main()
