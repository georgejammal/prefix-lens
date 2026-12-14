"""Train two direct full-vocabulary readers and compare them with fixed-layer J++."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F

from depth_common import BANK as DEPTH, make_decoder
from lens_evals.readout_evals.readout_evals import ReadoutResiduals
from selected_collect import BANK, HASH, LAYER, OUT, ROOT, load_rows

EPOCHS = 12
RANK = 256
SEED = 413
METHODS = ("linear", "gated")


# Train on synthetic prompts with competing latent concepts and measure transfer to the
# five real tasks.


def save(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


class Reader(nn.Module):
    def __init__(self, width, rank, gated):
        super().__init__()
        self.content = nn.Linear(width, rank, bias=True)
        self.to_head = nn.Linear(rank, width, bias=False)
        self.gate = nn.Linear(width, rank, bias=True) if gated else None
        if self.gate is not None:
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)

    def forward(self, x, head):
        features = self.content(x)
        if self.gate is not None:
            features = features * (2 * torch.sigmoid(self.gate(x)))
        output = self.to_head(features)
        return F.linear(output.to(head.dtype), head).float()


def variants(labels, device):
    width = max(map(len, labels))
    ids = torch.tensor([r + [0] * (width - len(r)) for r in labels], device=device)
    valid = (
        torch.arange(width, device=device)[None, :]
        < torch.tensor(list(map(len, labels)), device=device)[:, None]
    )
    return ids, valid


def selected_values(scores, labels):
    ids, valid = variants(labels, scores.device)
    return scores.gather(1, ids).masked_fill(~valid, -torch.inf)


def objective(scores, labels):
    return (scores.logsumexp(1) - selected_values(scores, labels).logsumexp(1)).mean()


def ranks(scores, labels):
    value = selected_values(scores, labels).amax(1)
    assert torch.isfinite(value).all()
    top = scores.topk(10, dim=1).values
    rank = (top > value[:, None]).sum(1) + 1
    # A constant eligible vocabulary is uninformative. Formatting has already been masked.
    flat = top[:, 0] == scores.masked_fill(~torch.isfinite(scores), torch.inf).amin(1)
    return rank.masked_fill(flat, 11), value


@torch.inference_mode()
def evaluate_synthetic(predict, inputs, rows, excluded):
    result = []
    for start in range(0, len(rows), 32):
        batch = rows[start : start + 32]
        logits = predict(inputs[start : start + 32])
        assert torch.isfinite(logits).all()
        logits[:, excluded] = -torch.inf
        rank, value = ranks(logits, [r["target_ids"] for r in batch])
        alternative = selected_values(logits, [r["other_ids"] for r in batch]).amax(1)
        for row, rank_i, delta in zip(
            batch, rank.tolist(), (value - alternative).tolist()
        ):
            result.append(
                {
                    key: row[key]
                    for key in (
                        "pair",
                        "side",
                        "family",
                        "target",
                        "other",
                        "answer",
                        "correct_answer",
                    )
                }
                | {"rank_capped_11": rank_i, "selected_minus_other": delta}
            )
    return pd.DataFrame(result)


def train(kind, inputs, rows, head, excluded):
    train_idx = [i for i, r in enumerate(rows) if r["split"] == "train"]
    val_idx = [i for i, r in enumerate(rows) if r["split"] == "validation"]
    validation = [rows[i] for i in val_idx]
    torch.manual_seed(SEED)
    reader = Reader(inputs.shape[1], RANK, kind == "gated").to(inputs.device)
    optimizer = torch.optim.AdamW(reader.parameters(), lr=0.0003, weight_decay=0.01)
    last = OUT / f"{kind}-last.pt"
    best_file = OUT / f"{kind}-best.pt"
    best = (-1.0, -1.0)
    first = 0
    if last.exists():
        ck = torch.load(last, map_location=inputs.device, weights_only=True)
        assert ck["hash"] == HASH
        reader.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        first, best = ck["epoch"] + 1, tuple(ck["best"])
    for epoch in range(first, EPOCHS):
        reader.train()
        perm = torch.randperm(
            len(train_idx), generator=torch.Generator().manual_seed(SEED + epoch)
        ).tolist()
        order = [train_idx[j] for j in perm]
        total = 0.0
        for begin in range(0, len(order), 32):
            take = order[begin : begin + 32]
            logits = reader(inputs[take], head)
            loss = objective(logits, [rows[i]["target_ids"] for i in take])
            if not torch.isfinite(loss):
                raise ValueError("nonfinite training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(reader.parameters(), 1.0)
            optimizer.step()
            total += float(loss.detach()) * len(take)
        reader.eval()
        scored = evaluate_synthetic(
            lambda x: reader(x, head), inputs[val_idx], validation, excluded
        )
        score = (
            float((scored.rank_capped_11 <= 10).mean()),
            float(scored.selected_minus_other.gt(0).groupby(scored.pair).all().mean()),
        )
        if score > best:
            best = score
            save(dict(model=reader.state_dict(), epoch=epoch, score=score), best_file)
        save(
            dict(
                model=reader.state_dict(),
                optimizer=optimizer.state_dict(),
                epoch=epoch,
                best=best,
                hash=HASH,
            ),
            last,
        )
        print(
            kind,
            "epoch",
            epoch + 1,
            "full-vocab loss",
            total / len(order),
            "validation",
            score,
            flush=True,
        )
    ck = torch.load(best_file, map_location=inputs.device, weights_only=True)
    reader.load_state_dict(ck["model"])
    return reader.eval(), ck["epoch"] + 1


def load_benchmark():
    states, items = [], []
    for path in sorted(DEPTH.glob("eval-*.pt")):
        data = ReadoutResiduals.load(path)
        states.append(data.residuals_L_dict_PN[LAYER])
        for (task, item), candidates in zip(
            data.item_keys, data.candidate_ids_P_list, strict=True
        ):
            items.append((task, item, candidates))
    assert len(items) == 329 and sum(len(row[2]) for row in items) == 526
    return torch.cat(states).cuda(), items


@torch.inference_mode()
def benchmark(predict, inputs, items, excluded):
    result = []
    for start in range(0, len(items), 24):
        logits = predict(inputs[start : start + 24])
        assert torch.isfinite(logits).all()
        logits[:, excluded] = -torch.inf
        owner, labels, ids = [], [], []
        for i, (task, item, candidates) in enumerate(items[start : start + 24]):
            for word, surfaces in candidates.items():
                owner.append(i)
                ids.append(surfaces)
                labels.append((task, item, word))
        rank, _ = ranks(logits[owner], ids)
        result.extend((*key, r) for key, r in zip(labels, rank.tolist()))
    return pd.DataFrame(result, columns=["task", "item", "word", "rank_capped_11"])


def summarize_benchmark(frame):
    rows = []
    for cutoff in (5, 10):
        df = frame.assign(hit=frame.rank_capped_11.le(cutoff))
        by_item = df.groupby(["task", "item", "reader"]).hit.mean().unstack("reader")
        rng = np.random.default_rng(SEED)
        boots = []
        for task, group in by_item.groupby(level="task"):
            values = group.to_numpy()
            boots.append(
                values[rng.integers(len(values), size=(5000, len(values)))].mean(1)
            )
            for method, v in group.mean().items():
                rows.append(dict(task=task, k=cutoff, reader=method, recall=float(v)))
        macro = by_item.groupby(level="task").mean().mean()
        samples = np.mean(boots, axis=0)
        names = list(by_item.columns)
        for name, v in macro.items():
            row = dict(task="macro", k=cutoff, reader=name, recall=float(v))
            for ref in ("J++", "linear"):
                delta = samples[:, names.index(name)] - samples[:, names.index(ref)]
                lo, hi = np.quantile(delta, [0.025, 0.975])
                row.update(
                    {
                        f"delta_vs_{ref}": float(v - macro[ref]),
                        f"lo_vs_{ref}": lo,
                        f"hi_vs_{ref}": hi,
                    }
                )
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    assert (BANK / "collection.done").exists()
    OUT.mkdir(exist_ok=True)
    rows = load_rows()
    states = []
    for i in range(0, len(rows), 64):
        part = torch.load(
            BANK / f"states-{i:05d}.pt", map_location="cpu", weights_only=True
        )
        assert (part["hash"], part["layer"], part["start"]) == (HASH, LAYER, i)
        assert len(part["h"]) == len(rows[i : i + 64]) == len(part["greedy"])
        for row, token in zip(rows[i : i + 64], part["greedy"].tolist()):
            row["correct_answer"] = token in row["answer_ids"]
        states.append(part["h"])
    raw = torch.cat(states).float().cuda()
    idx = [i for i, r in enumerate(rows) if r["split"] == "train"]
    mean = raw[idx].mean(0)
    sd = raw[idx].std(0).clamp_min(0.05)
    save(dict(mean=mean.cpu(), sd=sd.cpu()), OUT / "normalization.pt")
    standardized = (raw - mean) / sd
    bench_raw, items = load_benchmark()
    bench_norm = (bench_raw - mean) / sd
    test_idx = [i for i, r in enumerate(rows) if r["split"] == "test"]
    test_rows = [rows[i] for i in test_idx]
    meta = json.loads((DEPTH / "decoder.json").read_text())
    assert meta["revision"] == "1cda14dd71a3f47115850eb790f416f165da1cb5"
    excluded = torch.tensor(meta["excluded"], device="cuda")
    with safe_open(meta["head_shard"], framework="pt", device="cpu") as src:
        head = src.get_tensor(meta["head_key"]).to("cuda", torch.bfloat16)
    reference = hf_hub_download(
        "koayon/jpp-lenses",
        "qwen3.6-27b/lens.pt",
        revision="237dab6ea0e611d964bf407f13ba1655f1a6ae43",
        local_files_only=True,
    )
    fitted = torch.load(reference, mmap=True, map_location="cpu", weights_only=True)
    jac = fitted["parameters"]["jacobians"][LAYER].to("cuda", torch.float32)
    decode, _ = make_decoder()

    def jpp(x):
        return decode(x.float() @ jac.T).float()

    bframes = [benchmark(jpp, bench_raw, items, excluded).assign(reader="J++")]
    with np.load(ROOT / "results/depth-grid/J++.npz", allow_pickle=False) as old:
        mapped = [
            i
            for i, (kind, left, _, _) in enumerate(old["points"])
            if kind == "real" and int(left) == LAYER
        ]
        assert len(mapped) == 1
        ref = pd.DataFrame(old["pairs"], columns=["task", "item", "word"]).assign(
            ref=old["ranks"][mapped[0]]
        )
    replay = bframes[0].merge(ref, on=["task", "item", "word"], validate="one_to_one")
    assert len(replay) == 526
    agreement = float((replay.rank_capped_11.eq(replay.ref)).mean())
    assert agreement > 0.97, f"J++ ranking replay failure: {agreement}"
    sframes = [
        evaluate_synthetic(jpp, raw[test_idx], test_rows, excluded).assign(reader="J++")
    ]
    epochs = {}
    for name in METHODS:
        reader, epochs[name] = train(name, standardized, rows, head, excluded)

        def predict(x):
            return reader(x, head)

        bframes.append(
            benchmark(predict, bench_norm, items, excluded).assign(reader=name)
        )
        sframes.append(
            evaluate_synthetic(
                predict, standardized[test_idx], test_rows, excluded
            ).assign(reader=name)
        )
    bench = pd.concat(bframes, ignore_index=True)
    train_words = {rows[i]["target"].casefold() for i in idx}
    bench["seen_training_target"] = bench.word.str.casefold().isin(train_words)
    bench.to_csv(OUT / "benchmark-ranks.csv", index=False)
    report = summarize_benchmark(bench)
    report.to_csv(OUT / "benchmark-summary.csv", index=False)
    synthetic = pd.concat(sframes, ignore_index=True)
    synthetic.to_csv(OUT / "synthetic-test.csv", index=False)
    metrics = []
    for (method, family), group in synthetic.groupby(["reader", "family"]):
        for clean_only in (False, True):
            keep = group.correct_answer.groupby(group.pair).transform("all")
            g = group[keep] if clean_only else group
            metrics.append(
                dict(
                    reader=method,
                    family=family,
                    both_outputs_correct=clean_only,
                    prompts=len(g),
                    pairs=g.pair.nunique(),
                    recall5=g.rank_capped_11.le(5).mean(),
                    recall10=g.rank_capped_11.le(10).mean(),
                    both_select_correct=g.selected_minus_other.gt(0)
                    .groupby(g.pair)
                    .all()
                    .mean(),
                )
            )
    pd.DataFrame(metrics).to_csv(OUT / "synthetic-summary.csv", index=False)
    print(report.query("task=='macro'").to_string(index=False), flush=True)
    (OUT / "completed.json").write_text(
        json.dumps(
            dict(
                manifest=HASH,
                layer=LAYER,
                epochs=epochs,
                job=os.environ["SLURM_JOB_ID"],
                jpp_capped_rank_agreement=agreement,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
