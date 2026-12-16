"""A supervised diagnostic for actor/action/patient binding and an untrained lexical check.
Uses a single prompt position. Only the calibration split supplies labels to the decoder.
"""

import time
import numpy as np
from engine import torch, read, save, tok_forms, scores, SOURCE, fingerprint
from roles import report, fit_predict
from torch.nn.functional import normalize


def gram(features, device):
    # Dividing by the number of unit vectors gives equal weight to each slot.
    x = torch.stack(features)
    n, k, d = x.shape
    K = torch.zeros(n, n, device=device)
    for start in range(0, k, 4):
        vals = x[:, start : start + 4].reshape(n, -1).to(device).float()
        K.addmm_(vals, vals.T)
    return (K / k).cpu().numpy()


@torch.no_grad()
def run_sentence(e, part):
    path = e.dest / part
    path.mkdir(exist_ok=True)
    rows = read(SOURCE / "sentences.json")
    assert len(rows) == 1152
    names = ["J++", "Prefix", "writes", "final"]
    mats = {key: [] for key in names}
    digest = fingerprint(SOURCE / "sentences.json")
    words = sorted({w for r in rows if r["split"] == "train" for w in r["roles"]})
    tokenmap = {w: sorted(set(tok_forms(e.tok, w)) - e.exclude) for w in words}
    save(path / "meta.json", dict(vocab=tokenmap, sha256=digest, layers=e.n))
    Kfile = path / "kernels.npz"
    if not Kfile.exists():
        frozen = []
        t = time.time()
        for i, row in enumerate(rows):
            ids = e.encode(row["prompt"])
            J, h, c, last = e.extract(ids)
            z = e.interaction(h, c)
            for name, v in zip(names, [J, z, c, last[None]]):
                mats[name].append(normalize(v.float(), dim=-1).bfloat16().cpu())
            if row["split"] != "train":
                # The entire vocabulary is scored blindly. Resolve gold ranks only afterward.
                tokens = [tokenmap[w] for w in row["roles"]]
                flag = any(not choices or set(choices) & set(ids) for choices in tokens)
                out = dict(id=row["id"], unscoreable=flag)
                if not flag:
                    for key, v in [("J++", J), ("Prefix", z)]:
                        out[key] = scores(e.decode(v), tokens).amin(0).tolist()
                frozen.append(out)
            if (i + 1) % 100 == 0:
                print("SENTENCES", i + 1, len(rows), round(time.time() - t, 1))
        save(path / "frozen.json", frozen)
        kernels = {name: gram(mats.pop(name), e.device) for name in names}
        with Kfile.with_suffix(".tmp").open("wb") as f:
            np.savez_compressed(f, **kernels)
        Kfile.with_suffix(".tmp").replace(Kfile)
    else:
        with np.load(Kfile) as file:
            kernels = {k: file[k] for k in names}
    tested = [r for r in rows if r["split"] != "train"]
    all_scores = {}
    for name, K in kernels.items():
        for power in [1, 2]:
            lex, values, pred = fit_predict(K, rows, power)
            tag = name + "-" + str(power)
            save(path / (tag + ".json"), pred)
            all_scores[tag] = report(pred, rows)
            # Open-vocabulary realization. Regress into directions derived from
            # the model's unembedding for training words, then use only THREE
            # vocabulary projections. A full sentence still uses a fixed scaffold.
            if not all(tokenmap.values()):
                continue
            decoded = []
            for ws, sc in zip(lex, values):
                proto = torch.stack(
                    [e.m._lm_head.weight[tokenmap[w][0]].float() for w in ws]
                )
                # Prefer the whitespace-prefixed lowercase form when available.
                for j, w in enumerate(ws):
                    ids = e.tok(" " + w, add_special_tokens=False).input_ids
                    if len(ids) == 1 and ids[0] in tokenmap[w]:
                        proto[j] = e.m._lm_head.weight[ids[0]].float()
                proto = normalize(proto, dim=-1)
                raw = torch.as_tensor(sc, dtype=torch.float32, device=e.device) @ proto
                vec = normalize(raw, dim=-1)
                # Cosine nearest neighbour over *all* semantic vocabulary entries.
                head = e.m._lm_head.weight
                norms = torch.cat(
                    [u.float().norm(dim=1).clamp(min=1e-10) for u in head.split(8192)]
                )
                ids = []
                for x in vec.split(48):
                    logits = (x.to(head.dtype) @ head.T).float() / norms
                    logits.index_fill_(1, e.masks["general"], -torch.inf)
                    ids.extend(logits.argmax(1).tolist())
                decoded.append([e.tok.decode([t]).lower().strip() for t in ids])
            full = [
                dict(id=r["id"], words=list(ws))
                for r, ws in zip(tested, zip(*decoded), strict=True)
            ]
            save(path / (tag + "-vocab.json"), full)
            all_scores[tag + "-vocab"] = report(full, rows)
            print(
                "SENTENCE",
                tag,
                [(k, r["sentence"], r["both"]) for k, r in all_scores[tag].items()],
            )
    save(path / "metrics.json", all_scores)

    # A final, independent test directly transplants attention outputs. It uses
    # no sentence calibration and no learned role labels.
    from donor import run_donor

    run_donor(e)
