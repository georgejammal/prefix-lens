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


@torch.no_grad()
def main():
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    run = Olmo()
    del run.maps  # readout always uses the two fitted lenses, never J++
    assert len(run.cases) == 227
    mask = json.loads((ROOT / "qwen-sweep-v3/vocabulary-mask.json").read_text())["olmo"]
    assert sorted(mask) == sorted(run.mask.tolist())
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
            record = score.grade(run.model, run.mask, x, labels)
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
    print("SCORED BOTH", len(run.cases))


if __name__ == "__main__":
    main()
