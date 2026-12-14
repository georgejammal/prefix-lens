"""Five disjoint calibration draws on 200 held-out displacements at N=16 and 32."""

import argparse
import fcntl
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from h_full import compute_batch
from hlens.graph import TransportGraph
from lens_evals.readout_evals.readout_evals import ReadoutResiduals
from workspace_lens import get_hf_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("layer", type=int, choices=[3, 7, 10, 14, 17, 21, 24])
    args = parser.parse_args()
    root = Path("..").resolve()
    model_name = "Qwen/Qwen3-1.7B"
    tag = model_name.split("/")[-1]
    out = root / "artifacts" / tag
    layer = args.layer
    dest = root / "results/P4" / tag / "breadth" / f"layer-{layer}"
    dest.mkdir(parents=True, exist_ok=True)
    guard = (dest / "run.lock").open("a")
    fcntl.flock(guard, fcntl.LOCK_EX)
    if (dest / "result.json").exists():
        return
    start = time.monotonic()
    frozen = json.loads((root / "results/selection" / tag / "locked.json").read_text())
    assert frozen["model"] == model_name
    means = torch.load(out / "means.pt", weights_only=True)
    cache = ReadoutResiduals.load(out / "held-out-residuals.pt")
    count = len(cache.item_keys)
    core = np.random.default_rng(84).choice(count, 8, replace=False)
    remaining = np.setdiff1d(np.arange(count), core)
    extra = np.random.default_rng(86).choice(remaining, 192, replace=False)
    selected = np.concatenate([core, extra])
    assert len(set(selected)) == 200
    model = get_hf_model(model_name, attn_implementation="eager")
    model._hf_model.float().eval().requires_grad_(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    vectors = (cache.residuals_L_dict_PN[layer][selected] - means[layer]).to(
        model.input_device
    )
    keys = [cache.item_keys[k] for k in selected]
    docs = json.loads((root / "artifacts/prompts.json").read_text())[:64]
    ids = [model.encode(text, max_length=128) for text in docs]
    coords = [
        (i, s) for i, tokens in enumerate(ids) for s in range(16, tokens.shape[1] - 1)
    ]
    blocks = np.random.default_rng(85).choice(
        len(coords), size=(5, 256), replace=False
    )[:, :32]
    checkpoints = out / "snr-breadth" / f"layer-{layer}"
    checkpoints.mkdir(exist_ok=True, parents=True)
    all_values = []
    for b, block in enumerate(blocks):
        values = []
        for offset in (0, 16):
            indices = block[offset : offset + 16]
            positions = [coords[q] for q in indices]
            path = checkpoints / f"block-{b}-offset-{offset}.pt"
            if path.exists():
                saved = torch.load(path, weights_only=True)
                assert saved["keys"] == keys and saved["positions"] == positions
                values.append(saved["sum"])
                continue
            total = torch.zeros(vectors.shape, dtype=torch.float64)
            previous = None
            for d, s in sorted(positions):
                if d != previous:
                    graph = TransportGraph(model, ids[d], layer)
                    previous = d
                derivative = graph.derivatives(s, "rlens")
                for lo in range(0, len(vectors), 8):
                    part = compute_batch(
                        derivative, graph.base[0, s], vectors[lo : lo + 8], "rlens"
                    )
                    total[lo : lo + len(part)] += part.detach().cpu()
            tmp = path.with_suffix(".partial")
            torch.save(dict(keys=keys, positions=positions, sum=total), tmp)
            tmp.replace(path)
            values.append(total)
            print("completed", layer, b, offset, flush=True)
        all_values.append([values[0] / 16, (values[0] + values[1]) / 32])
    nested = torch.stack([torch.stack(v) for v in all_values])
    rows = []
    for k, n in enumerate((16, 32)):
        samples = nested[:, k]
        signal = samples.mean(0)
        noise = (samples - signal).square().sum(-1).sum(0).div(4).sqrt()
        comparison = (nested[:, -1].sum(0) - nested[:, -1]) / 4
        cosine = torch.nn.functional.cosine_similarity(
            samples, comparison, dim=-1
        ).mean(0)
        snr = signal.norm(dim=-1) / noise.clamp_min(1e-12)
        for j, (task, item) in enumerate(keys):
            rows.append(
                dict(
                    layer=layer,
                    n=n,
                    task=task,
                    item=item,
                    snr=float(snr[j]),
                    cosine_to_other_blocks=float(cosine[j]),
                )
            )
    pd.DataFrame(rows).to_csv(dest / "raw.csv.gz", index=False)
    result = dict(
        model=model_name,
        layer=layer,
        split="held-out",
        displacements=200,
        draws=5,
        n=[16, 32],
        shared_eight_keys=keys[:8],
        displacement_keys=keys,
        blocks=[[coords[q] for q in block] for block in blocks],
        seconds=time.monotonic() - start,
        gpu=torch.cuda.get_device_name(),
        torch=str(torch.__version__),
        slurm_job=os.environ.get("SLURM_JOB_ID"),
    )
    (dest / "result.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
