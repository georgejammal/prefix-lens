"""Score both completed OLMo fits on identical live captures, including block 0."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

import score
from common import DATA, MODELS, MODES, OUT, REV, ROOT, fit_id
from workspace_lens.utils import load_lens_file

# The archived attention replay starts at layer 1. The live path uses embeddings
# for layer 0 and checks each prompt against the original readout coordinates.
sys.path.insert(0, str(ROOT / "kv-block-v1"))
from evaluate import Olmo


def load_maps(arm):
    meta = json.loads((OUT / "olmo" / arm / "fit.json").read_text())
    assert meta["signature"] == fit_id("olmo", arm)
    assert meta["revision"] == REV["olmo"] and meta["mode"] == MODES[arm]
    assert [x["prompt_idx"] for x in meta["prompts"]] == list(range(64))
    path = DATA / "olmo" / arm / "lens.pt"
    lens = load_lens_file(str(path), hf_model_name=MODELS["olmo"])
    assert lens.config.lrp_mode == MODES[arm]
    weights = lens.jacobians_L_dict_FN
    assert sorted(weights) == list(range(31))
    maps = torch.stack([weights[j] for j in range(31)]).cuda()
    assert maps.dtype == torch.float32 and maps.shape == (31, 4096, 4096)
    assert torch.isfinite(maps).all()
    return maps


def grade_both(model, mask, extra, x, labels):
    ids = [torch.tensor(k, device=x.device, dtype=torch.long) for k in labels.values()]
    result = {}
    for chunk in x.split(100):
        logits = model.unembed(chunk).float()
        for name, excluded in (("full", None), ("filtered", mask), ("live", extra)):
            if excluded is not None:
                logits.index_fill_(1, excluded, -torch.inf)
            top, values, _ = score.literal_top10(logits)
            best = torch.stack([logits.index_select(1, k).amax(1) for k in ids])
            assert torch.isfinite(values).all() and torch.isfinite(best).all()
            ranks = torch.stack(
                [1 + (logits > v[:, None]).sum(1, dtype=torch.int32) for v in best], 1
            )
            result.setdefault(name + "_ranks", []).append(ranks.cpu().numpy())
            result.setdefault(name + "_top10", []).append(top.cpu().numpy())
    result = {k: np.concatenate(v) for k, v in result.items()}
    assert np.all(result["live_ranks"] <= result["filtered_ranks"])
    assert np.all(result["filtered_ranks"] <= result["full_ranks"])
    return result


@torch.no_grad()
def main():
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    run = Olmo()
    del run.maps  # readout always uses the two fitted lenses, never J++
    assert len(run.cases) == 227
    mask = json.loads((ROOT / "qwen-sweep-v3/vocabulary-mask.json").read_text())["olmo"]
    # Live J++ excludes all punctuation. The archived evaluation spares
    # the arithmetic operators. Verify that this explains the entire delta.
    live = set(run.mask.tolist())
    archive = set(mask)
    operators = {
        4,
        9,
        10,
        12,
        14,
        61,
        334,
        353,
        482,
        489,
        611,
        1034,
        3146,
        6440,
        18028,
        25800,
    }
    assert live - archive == operators and not archive - live
    print("MASKS", len(archive), len(live), "arithmetic IDs", sorted(operators))
    archive_mask = torch.tensor(
        sorted(archive), device=run.mask.device, dtype=torch.long
    )
    extra = torch.tensor(sorted(operators), device=run.mask.device, dtype=torch.long)
    score.save_json(
        OUT / "olmo" / "mask-audit.json",
        {
            "filtered": sorted(archive),
            "live_extra": sorted(operators),
            "tokens": [run.model.tokenizer.decode([i]) for i in sorted(operators)],
        },
    )
    maps = {a: load_maps(a) for a in ("J", "R")}
    files = [
        Path(__file__),
        Path(score.__file__),
        ROOT / "kv-block-v1/evaluate.py",
        ROOT / "live-kv-v1/reader.py",
        ROOT / "live-kv-v1/experiment.py",
    ]
    code = b"".join(p.read_bytes() for p in files)
    tags = {
        a: hashlib.sha256(code + fit_id("olmo", a).encode()).hexdigest() for a in maps
    }
    folders = {a: OUT / "olmo" / a / "prompts" for a in maps}
    for folder in folders.values():
        folder.mkdir(exist_ok=True, parents=True)
    print("READY both maps, layers", run.blocks)
    for i, case in enumerate(run.cases):
        todo = {}
        for a, folder in folders.items():
            dest = folder / f"{i:03d}.npz"
            if dest.exists():
                with np.load(dest) as rec:
                    assert str(rec["signature"]) == tags[a] and int(rec["index"]) == i
            else:
                todo[a] = dest
        if not todo:
            continue
        ids, labels, coords, current, _, writes, _ = run.collect(i)
        assert len(ids) == case["length"] == writes.shape[1]
        w = writes[:, :-1].flip(1).float().contiguous()
        for a, dest in todo.items():
            x, chosen = score.readouts(
                current.float(), w, np.asarray(run.blocks), maps[a], i
            )
            assert np.array_equal(coords, chosen)
            # Decode once. Both masks use the identical logits. Keep the
            # archived mask as filtered (score.py), live as a separate check.
            record = grade_both(run.model, archive_mask, extra, x, labels)
            score.commit(
                dest,
                signature=tags[a],
                item=case["item"],
                task=case["task"],
                index=i,
                labels=list(labels),
                ids=ids,
                coords=coords,
                **record,
            )
        if i == 0 or (i + 1) % 25 == 0:
            print("SAVED BOTH", i + 1, "/", len(run.cases))
    for a in maps:
        print("SCORING", a)
        score.summarize(folders[a], run.cases, tags[a])
        tasks = np.asarray([case["task"] for case in run.cases])
        outcomes = []
        for idx in range(len(run.cases)):
            with np.load(folders[a] / f"{idx:03d}.npz") as result:
                ranks = result["live_ranks"]
                outcomes.append(
                    [(rows <= 10).any(0).mean() for rows in (ranks[:7], ranks[7:])]
                )
        scores = np.array(outcomes)
        by_task = {
            task: scores[tasks == task].mean(0).tolist() for task in sorted(set(tasks))
        }
        by_task["macro"] = np.mean(list(by_task.values()), axis=0).tolist()
        score.save_json(folders[a].parent / "live-recall10.json", by_task)
        print("LIVE seven, kv1000", a, by_task["macro"])
    print("SCORED BOTH", len(run.cases))


if __name__ == "__main__":
    main()
