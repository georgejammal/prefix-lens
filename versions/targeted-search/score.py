"""Score both lenses and both depth schedules from one frozen prefix capture."""

import argparse
import json
import os
import time
from pathlib import Path

from huggingface_hub import hf_hub_download
from safetensors import safe_open
import torch
from torch.nn import functional as F
from od_common import matrices as olmo_matrices
from workspace_lens.utils import load_lens_file
from search import evaluate
from settings import CAPTURE, COUNT, N, RESULTS, REV, ROOT, RUN, STORAGE, schedules


def tensor(file, key):
    with safe_open(str(file), framework="pt", device="cpu") as f:
        return f.get_tensor(key).to(device="cuda", dtype=torch.float32)


def weights(kind):
    if kind == "qwen":
        meta = json.loads((ROOT / "artifacts/depth-grid/decoder.json").read_text())
        assert meta["revision"] == REV[kind] and meta["norm_class"] == "Qwen3_5RMSNorm"
        head = tensor(meta["head_shard"], meta["head_key"])
        gain = 1 + tensor(meta["norm_shard"], meta["norm_key"])
        snap = hf_hub_download(
            "koayon/jpp-lenses",
            "qwen3.6-27b/lens.pt",
            revision="237dab6ea0e611d964bf407f13ba1655f1a6ae43",
            local_files_only=True,
        )
        maps = load_lens_file(snap, hf_model_name=meta["model"]).jacobians_L_dict_FN
    else:
        folder = (
            ROOT / "hf/hub/models--allenai--Olmo-3-7B-Instruct/snapshots" / REV[kind]
        )
        idx = json.loads((folder / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        head = tensor(folder / idx["lm_head.weight"], "lm_head.weight")
        gain = tensor(folder / idx["model.norm.weight"], "model.norm.weight")
        maps = olmo_matrices()
        meta = json.loads((STORAGE / "olmo-depth-hessian-v1/metadata.json").read_text())
        assert meta["revision"] == REV[kind]
    assert sorted(maps) == list(range(N[kind])) and gain.shape == (head.size(1),)
    maps = {l: m.to(device="cuda", dtype=torch.float32) for l, m in maps.items()}
    return head, gain, maps, torch.tensor(meta["excluded"], device="cuda")


def sources(record, maps, n, head, gain, mask):
    depths = record["layers"]
    past = record["past"].to(device="cuda", dtype=torch.float32)
    cur = record["current"].to(device="cuda", dtype=torch.float32)
    t = record["length"] - 1
    assert past.shape == (len(depths), t, head.shape[1]) and cur.shape == (
        n,
        head.shape[1],
    )
    if maps is not None:
        z_past = torch.stack([h @ maps[l].T for l, h in zip(depths, past, strict=True)])
        z_cur = torch.cat([cur[l : l + 1] @ maps[l].T for l in range(n)])
    else:
        z_past, z_cur = past, cur
    coords = [(p, l) for p in range(t) for l in depths] + [(t, l) for l in range(n)]
    z = torch.cat((z_past.transpose(0, 1).reshape(-1, head.shape[1]), z_cur))
    z = z * torch.rsqrt(z.square().mean(-1, keepdim=True) + 1e-12)
    scores = F.linear(z * gain, head)
    if not torch.isfinite(scores).all():
        raise FloatingPointError(record["uid"])
    # Check the cached mixture against decoding an equal-weight mixture directly.
    a, b = 0, len(z) - 1
    direct = F.linear(((z[a] + z[b]) * gain)[None], head)[0]
    torch.testing.assert_close(scores[a] + scores[b], direct, rtol=2e-4, atol=2e-4)
    scores.index_fill_(1, mask, -torch.inf)
    return coords, scores


@torch.inference_mode()
def main(kind, shard, shards):
    torch.set_float32_matmul_precision("highest")
    head, gain, maps, mask = weights(kind)
    n = N[kind]
    expected = json.loads((RUN / f"{kind}.json").read_text())
    assert len(expected) == COUNT[kind]
    dest = RESULTS / kind
    dest.mkdir(parents=True, exist_ok=True)
    for i in range(shard, len(expected), shards):
        path = dest / f"{i:03d}.json"
        if path.is_file():
            old = json.loads(path.read_text())
            assert (
                old["index"] == i
                and old["uid"] == expected[i]["uid"]
                and len(old["conditions"]) == 4
            )
            continue
        r = torch.load(
            CAPTURE / kind / f"{i:03d}.pt",
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
        assert (
            all(r[k] == v for k, v in expected[i].items())
            and r["revision"] == REV[kind]
        )
        assert r["layers"] == sorted(set().union(*schedules(n).values()))
        target_ids = {v for ids in r["labels"].values() for v in ids}
        assert target_ids and target_ids.isdisjoint(mask.tolist())
        last = r["length"] - 1
        out = dict(**expected[i], model=kind, revision=REV[kind], conditions={})
        for lens in ("logit", "jpp"):
            coords, all_scores = sources(
                r, maps if lens == "jpp" else None, n, head, gain, mask
            )
            for schedule, depths in schedules(n).items():
                use = [j for j, (p, l) in enumerate(coords) if p == last or l in depths]
                selected = [coords[j] for j in use]
                cache = all_scores.index_select(
                    0, torch.tensor(use, device=head.device)
                )
                anchors = [k * ((n + 1) // 8) for k in range(1, 8)]
                targets = evaluate(cache, selected, anchors, last, r["labels"])
                out["conditions"][f"{lens}-{schedule}"] = dict(
                    layers=depths, anchors=anchors, cached=len(use), targets=targets
                )
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(out))
        tmp.replace(path)
        print("scored", kind, i, r["task"], r["item"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=N)
    p.add_argument("shards", type=int)
    args = p.parse_args()
    main(args.model, int(os.environ["SLURM_ARRAY_TASK_ID"]), args.shards)
