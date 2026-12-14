"""Record the same model-specific benchmark cohort and 64+8 WikiText prompts."""

import json
import pandas as pd
import torch

import jpp_cli
from lens_evals.readout_evals.readout_evals import _item_readout_and_candidates
from workspace_lens.utils import (
    record_activations,
    get_position_mask_with_early_skips,
    token_ids_sha256,
)
from meeting_olmo import open_model
from od_common import DATA, ROOT, LAYERS, MODEL, REV, TAG, SIZES, save, load


@torch.no_grad()
def main():
    DATA.mkdir(parents=True, exist_ok=True)
    model = open_model()
    model._hf_model.eval().requires_grad_(False)
    graded = ROOT / "results/R1" / TAG
    archive = pd.read_csv(graded / "split.csv", keep_default_na=False)
    layers = [*LAYERS, 31]
    for kind, spec in (("fit", "fit"), ("eval", "held-out")):
        _, items, excluded = jpp_cli.load_items_and_exclusions(
            model,
            eval_data_dir="data/jlens/evaluations",
            correctness_csv=str(graded / "correctness.csv"),
            hf_model_name=MODEL,
            layers=LAYERS,
            readout_max_seq_len=512,
            items_spec=f"{spec}:0",
        )
        selected = archive[archive.split == spec]
        assert len(items) == SIZES[kind] and set(
            zip(selected["eval"], selected.item)
        ) == {(i.eval_slug, i.name) for i in items}
        for start in range(0, len(items), 16):
            path = DATA / f"{kind}-{start:03d}.pt"
            if path.is_file():
                continue
            vectors, keys, labels, positions = [], [], [], []
            for item in items[start : start + 16]:
                target = _item_readout_and_candidates(model, item, 512)
                t = target.readout_position
                _, acts = record_activations(model, item.prompt, 512, layers)
                h = torch.stack(
                    [
                        acts[l][[max(0, t - o) for o in (0, 1, 2, 4)]].cpu()
                        for l in layers
                    ]
                )
                assert t >= 0 and torch.isfinite(h).all()
                vectors.append(h)
                keys.append((item.eval_slug, item.name))
                labels.append(target.candidate_ids_by_intermediate)
                positions.append(t)
            save(
                dict(
                    h=torch.stack(vectors, dim=1),
                    keys=keys,
                    labels=labels,
                    positions=positions,
                ),
                path,
            )
        print("cohort complete", kind, len(items), flush=True)
    prompts = json.loads((ROOT / "artifacts/prompts.json").read_text())[:72]
    prior = json.loads((ROOT / "results/T1" / TAG / "result.json").read_text())[
        "fit_positions"
    ]
    ids = [model.encode(p, max_length=128) for p in prompts]
    eligible = [
        (d, t)
        for d, x in enumerate(ids[:64])
        for t in torch.where(get_position_mask_with_early_skips(x.shape[1], 16))[
            0
        ].tolist()
    ]
    order = torch.randperm(
        len(eligible), generator=torch.Generator().manual_seed(0)
    ).tolist()
    points = [eligible[i] for i in order[:16]]
    docs = {d for d, t in points}
    for start in range(0, 72, 8):
        path = DATA / f"wiki-{start:02d}.pt"
        if path.is_file():
            continue
        bank = {l: [] for l in layers}
        for d in range(start, start + 8):
            token, acts = record_activations(model, prompts[d], 128, layers)
            keep = get_position_mask_with_early_skips(token.shape[1], 16)
            if d < 64:
                assert (
                    token_ids_sha256(token[0]) == prior[d]["ids_sha256"]
                    and int(keep.sum()) == prior[d]["kept"]
                )
            if d in docs:
                save(
                    dict(h=torch.stack([acts[l].cpu() for l in layers])),
                    DATA / f"doc-{d:02d}.pt",
                )
            for l in layers:
                bank[l].append(acts[l][keep].cpu())
        save({l: torch.cat(rows) for l, rows in bank.items()}, path)
        print("WikiText", start + 8, flush=True)
    banks = [load(p) for p in sorted(DATA.glob("wiki-*.pt"))[:8]]
    means = {l: torch.cat([b[l] for b in banks]).float().mean(0) for l in LAYERS}
    assert all((DATA / f"doc-{d:02d}.pt").is_file() for d in docs)
    save(means, DATA / "means.pt")
    tmp = DATA / "metadata.tmp"
    tmp.write_text(
        json.dumps(
            dict(
                model=MODEL,
                revision=REV,
                points=points,
                excluded=sorted(map(int, excluded)),
                fit_positions=len(eligible),
                layers=LAYERS,
            )
        )
    )
    tmp.replace(DATA / "metadata.json")
    print("ready", len(eligible), flush=True)


if __name__ == "__main__":
    main()
