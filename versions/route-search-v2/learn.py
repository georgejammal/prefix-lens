"""Train only on the original calibration prompts, using four folds for model selection."""

import json, time, sys
from collections import Counter, defaultdict
import numpy as np
import torch
from torch.nn import functional as F
from source_data import (
    ROOT,
    REV,
    BENCH,
    FIT,
    OUT,
    raw,
    cache,
    load,
    freeze,
    commit,
    save_pt,
)
from proposals import select, BUDGETS
from filters import H, P, Filters, inputs, forward_vectors, sampled_logits
from methods import decode
from safetensors import safe_open

V = 768
M = 8
NUM_FORMS = 16


def raw_decoder(m):
    # Intentionally separate from the J++ loader. No Jacobian is loaded for training.
    def weight(file, k):
        with safe_open(str(file), framework="pt", device="cpu") as f:
            return f.get_tensor(k).to("cuda", torch.float32)

    if m == "qwen":
        meta = json.loads((ROOT / "artifacts/depth-grid/decoder.json").read_text())
        assert meta["revision"] == REV[m]
        head = weight(meta["head_shard"], meta["head_key"])
        gain = 1 + weight(meta["norm_shard"], meta["norm_key"])
    else:
        folder = ROOT / "hf/hub/models--allenai--Olmo-3-7B-Instruct/snapshots" / REV[m]
        ix = json.loads((folder / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        head = weight(folder / ix["lm_head.weight"], "lm_head.weight")
        gain = weight(folder / ix["model.norm.weight"], "model.norm.weight")
    mask = torch.tensor(
        json.loads((BENCH / "vocabulary-mask.json").read_text())[m], device="cuda"
    )
    return head, gain, mask


def get_sample(m, i, fit=True):
    x, r = raw(m, fit, i)
    e = load(cache(m, fit, i))
    assert e["ids"] == r["ids"] and e["revision"] == REV[m]
    return x.cuda(), {k: e[k].cuda() for k in ["last", "vnorm", "write"]}, r


def positive_indices(labels, vocab):
    loc = {v: j for j, v in enumerate(vocab)}
    ids = torch.zeros(M, NUM_FORMS, dtype=torch.long)
    valid = torch.zeros_like(ids, dtype=torch.bool)
    assert 0 < len(labels) <= M
    for j, forms in enumerate(labels.values()):
        assert 0 < len(forms) <= NUM_FORMS
        ids[j, : len(forms)] = torch.tensor([loc[v] for v in forms])
        valid[j, : len(forms)] = True
    return ids, valid


@torch.no_grad()
def build_data(m, decoder):
    head, gain, mask = decoder
    test = {
        (c["task"], c["item"]) for c in json.loads((BENCH / f"{m}.json").read_text())
    }
    seen = set()
    tasks = []
    data = defaultdict(list)
    rng = np.random.default_rng(412)
    legal = np.setdiff1d(np.arange(len(head)), mask.cpu().numpy())
    for i in range(FIT[m]):
        x, extra, r = get_sample(m, i)
        key = r["task"], r["item"]
        assert key not in seen and key not in test
        seen.add(key)
        tasks.append(r["task"])
        source, features, pos = inputs(x, extra)
        # Hard negatives come from a fixed, label-blind bank of <=199 raw mixtures.
        init = Filters().cuda()
        v, _, _ = forward_vectors(x, extra, init)
        top = decode(v, *decoder).cpu().numpy()
        positive = [v for group in r["labels"].values() for v in group]
        # Rank-major order includes the difficult distractors from every time position.
        vocab = list(
            dict.fromkeys(
                positive
                + top.T.flatten().tolist()
                + rng.choice(legal, V, replace=False).tolist()
            )
        )[:V]
        assert len(vocab) == V
        ids, valid = positive_indices(r["labels"], vocab)
        projected = (source * gain) @ head[vocab].T
        gram = source @ source.transpose(1, 2) / source.size(-1)
        # Check the accelerated training expression against the actual LM head.
        if i % 20 == 0:
            approx = sampled_logits(init(features), projected, gram)
            exact = (v[7:] * gain) @ head[vocab].T
            torch.testing.assert_close(
                approx.flatten(0, 1), exact, atol=2e-4, rtol=2e-4
            )
        for k, a in [("logits", projected), ("gram", gram), ("features", features)]:
            data[k].append(F.pad(a, (0, 0) * (a.ndim - 1) + (0, P - len(pos))))
        data["pos"].append(torch.arange(P, device="cuda") < len(pos))
        data["ids"].append(ids.cuda())
        data["valid"].append(valid.cuda())
        if i % 20 == 0:
            print("prepared training prompt", i, flush=True)
    return {k: torch.stack(v) for k, v in data.items()}, tasks


def objective(net, d, weights, temp):
    w = net(d["features"])
    logits = sampled_logits(w, d["logits"], d["gram"]).flatten(1, 2)
    # Smooth multiple-instance likelihood. A concept can appear at any position/head.
    b, n, _ = logits.shape
    scores = F.log_softmax(logits / 2.0, -1)
    ids = d["ids"].view(b, 1, -1).expand(-1, n, -1)
    selected = scores.gather(2, ids).reshape(b, n, M, NUM_FORMS)
    lp = torch.logsumexp(selected.masked_fill(~d["valid"][:, None], -1e4), dim=3)
    ok = d["pos"].repeat_interleave(H, 1)[:, :, None]
    best = temp * torch.logsumexp(lp.masked_fill(~ok, -1e4) / temp, dim=1)
    valid = d["valid"].any(-1)
    return -(((best * valid).sum(1) / valid.sum(1)) * weights).sum()


def fit(data, tasks, train, cfg):
    count = Counter(tasks[i] for i in train)
    weights = torch.tensor([1.0 / count[tasks[i]] ** 0.5 for i in train], device="cuda")
    weights = weights / weights.sum()
    d = {k: v[train] for k, v in data.items()}
    net = Filters(cfg["native"]).cuda()
    optim = torch.optim.Adam(net.parameters(), lr=0.018)
    for step in range(cfg["steps"]):
        optim.zero_grad(set_to_none=True)
        loss = objective(net, d, weights, cfg["temp"]) + cfg["reg"] * net.penalty()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optim.step()
    assert torch.isfinite(loss)
    return net.eval()


def designs():
    return {
        f"{'native' if native else 'residual'}_{tag}": dict(
            native=native, reg=reg, temp=t, steps=s
        )
        for native in [False, True]
        for tag, reg, t, s in [
            ("early", 0.5, 0.45, 18),
            ("sharp", 0.2, 0.20, 50),
            ("smooth", 0.12, 0.8, 65),
        ]
    }


@torch.no_grad()
def validate(m, nets, which, decoder, store):
    for i in which:
        x, e, r = get_sample(m, i)
        for name, net in nets.items():
            v, pos, w = forward_vectors(x, e, net)
            ids = decode(v, *decoder).cpu().numpy()
            order = select(ids, limit=min(100, len(ids)))
            hits = np.array(
                [
                    [np.isin(ids[order[:b]], forms).any() for b in BUDGETS]
                    for forms in r["labels"].values()
                ]
            )
            store[name][r["task"]].append(hits.mean(0))


def main(m, stage):
    print(m, torch.cuda.get_device_name(), flush=True)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(471)
    start = time.time()
    plans = designs()
    folder = OUT / m / stage
    freeze(folder / "plan.json", plans)
    decoder = raw_decoder(m)
    d, tasks = build_data(m, decoder)
    by_task = defaultdict(list)
    for i, t in enumerate(tasks):
        by_task[t].append(i)
    rng = np.random.default_rng(712)
    folds = np.zeros(len(tasks), dtype=int)
    for j, indices in enumerate(by_task.values()):
        folds[rng.permutation(indices)] = (np.arange(len(indices)) + j) % 4
    metrics = {name: defaultdict(list) for name in [*plans, "init"]}
    for f in range(4):
        train = np.flatnonzero(folds != f).tolist()
        check = np.flatnonzero(folds == f).tolist()
        nets = {name: fit(d, tasks, train, cfg) for name, cfg in plans.items()}
        nets["init"] = Filters().cuda()
        validate(m, nets, check, decoder, metrics)
        print("finished fold", f, "elapsed", round(time.time() - start, 1), flush=True)
    scores = {
        k: np.mean([np.mean(q, axis=0) for q in v.values()], axis=0).tolist()
        for k, v in metrics.items()
    }
    selected = {}
    for branch in ("native", "residual"):
        name = max(
            [k for k in plans if k.startswith(branch)],
            key=lambda k: (scores[k][-1], scores[k][-2]),
        )
        selected[branch] = name
        net = fit(d, tasks, list(range(FIT[m])), plans[name])
        save_pt(
            folder / (branch + ".pt"),
            {k: v.detach().cpu() for k, v in net.state_dict().items()},
        )
    report = dict(
        scores=scores,
        selected=selected,
        folds=folds.tolist(),
        peak_gb=torch.cuda.max_memory_allocated() / 1e9,
    )
    commit(folder / "feedback.json", report)
    print("DONE", selected, scores, "peak_GB", report["peak_gb"], flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
