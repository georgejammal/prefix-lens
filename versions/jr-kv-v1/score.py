"""Merge a complete fit and compare seven current states to 1,000 pure KV pairs."""

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from jlens.hf import HFLensModel
from workspace_lens.config import LensConfig
from workspace_lens.lenses import JacobianLens
from common import (
    CAPTURE,
    COUNT,
    MODELS,
    MODES,
    N,
    OUT,
    REV,
    ROOT,
    SHARDS,
    STORAGE,
    save_json,
    shard_indices,
    snapshot,
)
from sharded import directory as data_root, fit_id
from reader import sample, rms
from run import commit, literal_top10


def merge(kind, lens):
    directory = data_root(kind) / kind / lens
    tag = fit_id(kind, lens)
    total = {}
    records = []
    for shard in range(SHARDS[kind]):
        z = torch.load(
            directory / f"shard-{shard}.pt",
            mmap=True,
            map_location="cpu",
            weights_only=True,
        )
        assert z["signature"] == tag and z["shard"] == shard
        assert [r["prompt_idx"] for r in z["records"]] == shard_indices(kind, shard)
        cfg = LensConfig.from_dict(z["config"])
        assert cfg.hf_model_name == MODELS[kind] and cfg.lrp_mode == MODES[lens]
        assert sorted(z["sums"]) == list(range(N[kind]))
        records.extend(z["records"])
        for layer, matrix in z["sums"].items():
            if shard == 0:
                total[layer] = matrix.clone()
            else:
                total[layer].add_(matrix)
        del z, matrix
    assert [r["prompt_idx"] for r in records] == list(range(64))
    count = sum(r["num_source_positions"] for r in records)
    assert count > 0 and (kind != "qwen" or count == 7104)
    for matrix in total.values():
        matrix.div_(count)
        assert torch.isfinite(matrix).all() and matrix.norm() > 0
    cfg.num_prompts_trained_on = cfg.next_prompt_idx = len(records)
    fitted = JacobianLens(jacobians=total, config=cfg)
    tmp = directory / "lens.pt.tmp"
    fitted.save(str(tmp), dtype=torch.float32)
    tmp.replace(directory / "lens.pt")
    save_json(
        OUT / kind / lens / "fit.json",
        dict(
            signature=tag,
            model=MODELS[kind],
            revision=REV[kind],
            mode=MODES[lens],
            positions=count,
            prompts=records,
        ),
    )
    print("MERGED", kind, lens, len(records), count)
    return torch.stack([total[l].cuda() for l in range(N[kind])])


def decoder(kind):
    folder = snapshot(kind)
    index = json.loads((folder / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    config = json.loads((folder / "config.json").read_text())

    def tensor(name):
        with safe_open(str(folder / index[name]), framework="pt", device="cpu") as f:
            return f.get_tensor(name).to("cuda", torch.bfloat16)

    if kind == "qwen":
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNorm as Norm

        config = config.get("text_config", config)
        norm_name = "model.language_model.norm.weight"
    else:
        from transformers.models.olmo3.modeling_olmo3 import Olmo3RMSNorm as Norm

        norm_name = "model.norm.weight"
    head = tensor("lm_head.weight")
    norm = Norm(head.shape[1], eps=config["rms_norm_eps"]).to("cuda", torch.bfloat16)
    norm.load_state_dict({"weight": tensor(norm_name)})
    linear = torch.nn.Linear(head.shape[1], head.shape[0], bias=False, device="meta")
    linear.weight = torch.nn.Parameter(head, requires_grad=False)

    class Decoder:
        unembed = HFLensModel.unembed
        _final_norm = norm.eval()
        _lm_head = linear.eval()
        _logit_softcap = None

    mask = json.loads((ROOT / "qwen-sweep-v3/vocabulary-mask.json").read_text())[kind]
    return Decoder(), torch.tensor(mask, device="cuda", dtype=torch.long)


def readouts(current, writes, blocks, maps, i):
    n = len(current)
    anchors = [(n + 1) * k // 8 for k in range(1, 8)]
    # sample reserves seven slots for its original anchors. Request seven
    # additional sites and evaluate the anchors in a separate arm.
    coords = sample(n, blocks, writes.shape[1] + 1, i, budget=1007)
    assert coords.shape == (1000, 3) and len(np.unique(coords, axis=0)) == 1000
    c = torch.bmm(current[:, None, :], maps.transpose(1, 2)).squeeze(1)
    layer_ids = torch.as_tensor(blocks, device=maps.device, dtype=torch.long)
    w = torch.bmm(writes, maps.index_select(0, layer_ids).transpose(1, 2))
    a, b, lag = coords.T
    index = np.searchsorted(blocks, b)
    assert np.array_equal(blocks[index], b)
    mixture = 0.5 * rms(c[a]) + 0.5 * rms(w[index, lag - 1])
    return torch.cat([c[anchors], mixture]), coords


def grade(model, mask, vectors, labels):
    output = {
        "full_ranks": [],
        "filtered_ranks": [],
        "full_top10": [],
        "filtered_top10": [],
    }
    ids = [
        torch.tensor(forms, device=vectors.device, dtype=torch.long)
        for forms in labels.values()
    ]
    # Project once per row. Apply the benchmark mask only after recording full ranks.
    for batch in vectors.split(100):
        logits = model.unembed(batch).float()
        for name in ("full", "filtered"):
            if name == "filtered":
                logits.index_fill_(1, mask, -torch.inf)
            top, values, _ = literal_top10(logits)
            best = torch.stack([logits.index_select(1, k).amax(1) for k in ids])
            assert torch.isfinite(values).all() and torch.isfinite(best).all()
            ranks = torch.stack(
                [1 + (logits > v[:, None]).sum(1, dtype=torch.int32) for v in best], 1
            )
            output[name + "_ranks"].append(ranks.cpu().numpy())
            output[name + "_top10"].append(top.cpu().numpy())
    record = {name: np.concatenate(items) for name, items in output.items()}
    assert np.all(record["filtered_ranks"] <= record["full_ranks"])
    return record


def summarize(folder, cases, signature):
    by_arm = {}
    for i, case in enumerate(cases):
        with np.load(folder / f"{i:03d}.npz") as z:
            assert str(z["signature"]) == signature and str(z["item"]) == case["item"]
            for vocab in ("full", "filtered"):
                ranks = z[vocab + "_ranks"]
                assert ranks.shape == (1007, len(z["labels"]))
                for arm, block in (("seven", ranks[:7]), ("kv1000", ranks[7:])):
                    by_arm.setdefault((vocab, arm), []).append((block <= 10).any(0))
    rows = []
    tasks = np.array([c["task"] for c in cases])
    assert len(set(tasks)) == 5
    for (vocab, arm), hits in by_arm.items():
        per_prompt = np.array([h.mean() for h in hits])
        values = {t: per_prompt[tasks == t].mean() for t in sorted(set(tasks))}
        for task, score in [("macro", np.mean(list(values.values()))), *values.items()]:
            select = [h for h, t in zip(hits, tasks) if task == "macro" or t == task]
            pooled = np.concatenate(select)
            rows.append(
                dict(
                    vocabulary=vocab,
                    arm=arm,
                    task=task,
                    prompts=len(select),
                    targets=len(pooled),
                    hits=int(pooled.sum()),
                    recall10=round(100 * score, 6),
                )
            )
            if task == "macro":
                print(rows[-1])
    tmp = folder.parent / "recall10.tmp"
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(folder.parent / "recall10.csv")


@torch.inference_mode()
def main(kind, lens):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    folder = OUT / kind / lens / "prompts"
    folder.mkdir(exist_ok=True, parents=True)
    cases = json.loads((ROOT / "readout-ablation-v2" / f"{kind}.json").read_text())
    assert len(cases) == COUNT[kind]
    tag = hashlib.sha256(
        fit_id(kind, lens).encode() + Path(__file__).read_bytes()
    ).hexdigest()
    maps = merge(kind, lens)
    model, mask = decoder(kind)
    live = (
        ROOT
        / "results/live-kv-v1"
        / ("qwen-staged" if kind == "qwen" else kind)
        / "readout"
    )
    for i, case in enumerate(cases):
        dest = folder / f"{i:03d}.npz"
        if dest.exists():
            with np.load(dest) as z:
                assert str(z["signature"]) == tag and int(z["index"]) == i
            continue
        raw = torch.load(
            CAPTURE / kind / f"{i:03d}.pt",
            weights_only=True,
            mmap=True,
            map_location="cpu",
        )
        native = torch.load(
            STORAGE / "route-search-v2/native" / kind / "test" / f"{i:03d}.pt",
            weights_only=True,
            mmap=True,
            map_location="cpu",
        )
        assert (
            raw["revision"] == native["revision"] == REV[kind]
            and raw["ids"] == native["ids"]
        )
        assert (
            raw["item"] == case["item"]
            and raw["task"] == case["task"]
            and raw["index"] == i
        )
        assert raw["layers"] == list(range(N[kind]))
        layers = np.asarray(native["layers"])
        use = layers < N[kind]
        assert use.sum() == (15 if kind == "qwen" else 31)
        w = native["write"][use, :-1].flip(1).cuda().float().contiguous()
        x, coords = readouts(raw["current"].cuda().float(), w, layers[use], maps, i)
        with np.load(live / dest.name) as ref:
            assert np.array_equal(ref["coords"], coords[:993])
            assert ref["ids"].reshape(-1).tolist() == raw["ids"]
            assert ref["labels"].tolist() == list(raw["labels"])
        record = grade(model, mask, x, raw["labels"])
        commit(
            dest,
            signature=tag,
            item=case["item"],
            task=case["task"],
            index=i,
            labels=list(raw["labels"]),
            ids=raw["ids"],
            coords=coords,
            **record,
        )
        if i % 50 == 0:
            print("READOUT", i + 1, "/", len(cases))
    summarize(folder, cases, tag)
    print("SCORED", kind, lens, len(cases))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
