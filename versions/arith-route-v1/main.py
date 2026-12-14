"""OLMo arithmetic. Only the calibration stage sees labels before selection."""

import json, time, faulthandler
from pathlib import Path
import torch, numpy as np
from lens_evals.eval_utils import (
    candidate_token_ids,
    all_non_semantic_token_ids,
    ORDER_OPS_SYNONYMS,
    next_token_matches_target,
)
from common import ROOT, save
from screen import load_maps, commit
from paths import initialize
from representation import extract, rms, signature
from reader import Capture, sample

HERE = Path(__file__).resolve().parent
OUT = ROOT / "results" / HERE.name


# Use 96 arithmetic calibration expressions to rank heads and fit signed pooling weights
# on frozen J++ features.


def data(split):
    return json.loads((HERE / f"{split}.json").read_text())


def digit(tok, s):
    ids = tok(s, add_special_tokens=False).input_ids
    assert len(ids) == 1, (s, ids)
    return ids[0]


def bank(m, M, ids, test=False):
    # Both hooks observe the same clean forward pass.
    L = len(M)
    with Capture(m, [L], list(range(L)) if test else []).hooks() as cap:
        h, c, d, ck, strength = extract(m, ids, L)
    transpose = M.transpose(1, 2)
    z = (h[:, None] @ transpose).squeeze(1)
    a = c @ transpose
    net = (c + d) @ transpose
    features = dict(
        state=rms(z),
        att=rms(a.flatten(0, 1)),
        native=rms(c.flatten(0, 1)),
        net=rms(net.flatten(0, 1)),
    )
    return features, h, z, a, strength, ck, cap


def margin(m, x, y, f):
    # Exact two-column margin under the model's final gain, before BF16 rounding.
    # Calibration uses no complete vocabulary projections.
    diff = m._lm_head.weight[[y, f]].float()
    return (x @ ((diff[0] - diff[1]) * m._final_norm.weight.float())).cpu().numpy()


def matrix(cols):
    return {**cols, "both": np.hstack((cols["state"], cols["att"]))}


def fit(cols):
    # For reciprocal pairs fit a linear combination that prefers the right
    # numeral in both directions. Solve ridged least squares in the dual.
    weights = {}
    for name, D in matrix(cols).items():
        D = D.astype(float)
        G = D @ D.T
        lam = np.trace(G) / len(G)
        w = D.T @ np.linalg.solve(G + lam * np.eye(len(G)), np.ones(len(G)))
        weights[name] = w / np.linalg.norm(w)
        assert np.isfinite(weights[name]).all()
    return weights


def project(m, mask, x, labels):
    out = []
    for chunk in x.split(128):
        logits = m.unembed(chunk)
        logits.index_fill_(1, mask, -torch.inf)
        b = torch.stack([logits[:, ids].amax(1) for ids in labels], 1)
        rank = torch.stack(
            [1 + (logits > col[:, None]).sum(1, dtype=torch.int32) for col in b.T], 1
        )
        top = logits.topk(10).indices
        out.append(torch.cat((rank, top.int()), 1))
    return torch.cat(out).cpu().numpy()


def choose(features, h, z, a, strength, w, order, cap, M, seq, seed):
    L, H = a.shape[:2]
    flat = a.flatten(0, 1)
    # The fitted reader emits exactly one vector. No query prompt labels enter.
    full = {**features, "both": torch.cat([features["state"], features["att"]])}
    pools = {k: v[None] @ full[k] for k, v in w.items()}
    heads = order[:64]

    def mix(ix):
        return 0.5 * (rms(z[ix // H]) + rms(flat[ix]))

    idx = strength.topk(min(H, 8), dim=1).indices
    group = a.gather(1, idx[:, :, None].expand(-1, -1, a.size(-1))).sum(1)
    # Same random lag sequence within each pair of equal-length counterfactuals.
    coords = sample(L, range(L), seq, seed, budget=71)
    assert len(coords) == 64
    writes = torch.stack(
        [cap.writes(j, np.arange(seq - 1), seq).float().flip(0) for j in range(L)]
    )
    past = writes @ M.transpose(1, 2)
    i, j, lag = torch.as_tensor(coords, device=z.device).T
    prefix = 0.5 * (rms(z[i]) + rms(past[j, lag - 1]))
    picks = {
        "logit": h,
        "jpp": z,
        "prefix": prefix,
        "group": group,
        "fit_att": flat[heads],
        "fit_mix": mix(heads),
        "random_mix": mix(
            torch.as_tensor(
                np.random.default_rng(seed).permutation(len(flat))[:64], device=z.device
            )
        ),
        **{"pool_" + k: v for k, v in pools.items()},
    }
    assert all(0 < len(v) <= 64 and torch.isfinite(v).all() for v in picks.values())
    return picks, coords, idx


@torch.no_grad()
def main():
    t = time.monotonic()
    faulthandler.dump_traceback_later(300, repeat=True)
    OUT.mkdir(parents=True, exist_ok=True)
    sig = signature(
        Path(__file__),
        HERE / "fit.json",
        HERE / "contrast.json",
        HERE / "official.json",
        ROOT / "concept-routing-v1/representation.py",
        ROOT / "live-kv-v1/reader.py",
    )
    m = initialize()
    M = load_maps("olmo")
    tok = m.tokenizer
    device = M.device

    def forms(s):
        return candidate_token_ids(tok, s, expand_order_ops_synonyms=True)

    spare = {p for s in ORDER_OPS_SYNONYMS for p in forms(s)}
    mask = torch.tensor(
        sorted(all_non_semantic_token_ids(tok, m._lm_head.weight.shape[0]) - spare),
        device=device,
        dtype=torch.long,
    )
    print("READY", sig, len(mask), time.monotonic() - t)
    fitrows = []
    for k, c in enumerate(data("fit")):
        path = OUT / f"fit-{k:03}.npz"
        if not path.exists():
            ids = m.encode(c["prompt"])
            features, *_ = bank(m, M, ids)
            y, f = [digit(tok, s) for s in [c["intermediates"][0], c["foil"]]]
            assert y not in ids and f not in ids and y != f
            stats = {key: margin(m, x, y, f) for key, x in features.items()}
            commit(path, sig=sig, **stats)
            del features, _
        with np.load(path) as raw:
            assert raw["sig"].item() == sig
            fitrows.append({key: raw[key] for key in raw.files if key != "sig"})
        if k == 0 or (k + 1) % 16 == 0:
            print("CALIBRATE", k + 1, time.monotonic() - t)
    cols = {key: np.stack([rec[key] for rec in fitrows]) for key in fitrows[0]}
    weights = fit(cols)
    # Each column is one layer/head. The 96 calibration expressions fix one
    # global order. Never rerank heads using the test numeral or its decoy.
    order = np.argsort(-cols["att"].mean(0), kind="stable")
    commit(OUT / "weights.npz", sig=sig, order=order, **weights)
    w = {
        key: torch.tensor(v, device=device, dtype=torch.float32)
        for key, v in weights.items()
    }
    order = torch.tensor(order.copy(), device=device)
    print("FROZEN", order[:6].tolist(), time.monotonic() - t)
    for split in ["official", "contrast"]:
        cases = data(split)
        for k, c in enumerate(cases):
            path = OUT / f"{split}-{k:03}.npz"
            if path.exists():
                with np.load(path) as r:
                    assert r["sig"].item() == sig
                continue
            ids = m.encode(c["prompt"])
            features, h, z, a, strength, ck, cap = bank(m, M, ids, True)
            picks, coords, groups = choose(
                features, h, z, a, strength, w, order, cap, M, ids.shape[1], c["seed"]
            )
            # First access to this case's expected labels and the clean prediction.
            pred = tok.decode([int(m.unembed(cap.states[31]).argmax())])
            target, op = c["intermediates"]
            labels = [forms(s) for s in [target, c["foil"], op, c["opfoil"]]] + [
                [digit(tok, s)] for s in [target, c["foil"]]
            ]
            assert all(labels) and not set(mask.tolist()).intersection(
                set(sum(labels, []))
            )
            seq = ids[0].tolist()
            if split == "official":
                old = json.loads(
                    (
                        ROOT / f"results/three-lens-evals/olmo/arithmetic/{k:03}.json"
                    ).read_text()
                )
                assert (
                    seq == old["ids"]
                    and labels[:2] == old["rows"][0]["forms"]
                    and labels[2:4] == old["rows"][1]["forms"]
                )
            results = project(m, mask, torch.cat(list(picks.values())), labels)
            parts = np.split(results, np.cumsum([len(x) for x in picks.values()])[:-1])
            commit(
                path,
                sig=sig,
                item=c["name"],
                ids=seq,
                pred=pred,
                correct=next_token_matches_target(pred, c["target"]),
                visible=[bool(set(seq) & set(x)) for x in labels],
                coords=coords,
                groups=groups.cpu().numpy(),
                ck=ck.cpu().numpy(),
                **dict(zip(picks, parts)),
            )
            if k == 0 or (k + 1) % 10 == 0 or k + 1 == len(cases):
                print("SAVED", split, k + 1, time.monotonic() - t)
    print("COMPLETE", torch.cuda.max_memory_allocated() / 1e9, time.monotonic() - t)


if __name__ == "__main__":
    main()
