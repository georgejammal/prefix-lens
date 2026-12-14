"""Collect centered-direction inputs and pinned calibration sequences for Qwen3.6-27B."""

import json
from pathlib import Path
from contextlib import ExitStack
import torch
import pandas as pd
import jpp_cli as cli
from depth_common import ROOT, BANK
from hlens.device import staged_dispatch
from lens_evals.readout_evals.readout_evals import _item_readout_and_candidates
from workspace_lens import get_hf_model
from workspace_lens.utils import record_activations, get_position_mask_with_early_skips
from h_prepare import pinned_revision
from depth_collect import MODEL, REV

DEST = ROOT / "artifacts/hessian-all-v1"


def save(value, path):
    p = path.with_suffix(".tmp")
    torch.save(value, p)
    p.replace(path)


def collect():
    DEST.mkdir(exist_ok=True, parents=True)
    model = get_hf_model(
        MODEL,
        revision=REV,
        attn_implementation="sdpa",
        device_map="auto",
        max_memory={0: "30GiB", 1: "33GiB", "cpu": "20GiB"},
    )
    model._hf_model.eval().requires_grad_(False)
    assert pinned_revision(MODEL, model) == REV
    layers = list(range(64))
    _, items, excluded = cli.load_items_and_exclusions(
        model,
        eval_data_dir="data/jlens/evaluations",
        correctness_csv="data/jlens/evaluations/model_correctness.csv",
        hf_model_name=MODEL,
        layers=layers[:-1],
        readout_max_seq_len=512,
        items_spec="held-out:0",
    )
    manifest = pd.read_csv(ROOT / "artifacts/published-model-split.csv").query(
        'split=="held-out"'
    )
    assert len(items) == 329 and set(zip(manifest["eval"], manifest.item)) == {
        (i.eval_slug, i.name) for i in items
    }
    from lens_evals.readout_evals.readout_evals import ReadoutResiduals

    _, fit_items, _ = cli.load_items_and_exclusions(
        model,
        eval_data_dir="data/jlens/evaluations",
        correctness_csv="data/jlens/evaluations/model_correctness.csv",
        hf_model_name=MODEL,
        layers=layers[:-1],
        readout_max_seq_len=512,
        items_spec="fit:0",
    )
    assert len(fit_items) == 80 and not {(i.eval_slug, i.name) for i in items} & {
        (i.eval_slug, i.name) for i in fit_items
    }
    for kind, cohort in (("eval", items), ("fit", fit_items)):
        for first in range(0, len(cohort), 24):
            path = DEST / f"{kind}-{first:03d}.pt"
            if path.exists():
                continue
            old = ReadoutResiduals.load(BANK / path.name) if kind == "eval" else None
            vectors = []
            readpos = []
            labels = []
            keys = []
            for item in cohort[first : first + 24]:
                spec = _item_readout_and_candidates(model, item, 512)
                t = spec.readout_position
                _, acts = record_activations(model, item.prompt, 512, layers)
                vect = torch.stack(
                    [
                        x[[max(0, t - offset) for offset in (0, 1, 2, 4)]].cpu()
                        for _, x in sorted(acts.items())
                    ]
                )
                assert torch.isfinite(vect).all() and t >= 0
                vectors.append(vect)
                readpos.append(t)
                keys.append((item.eval_slug, item.name))
                labels.append(spec.candidate_ids_by_intermediate)
            vec = torch.stack(vectors, dim=1)
            if old is not None:
                assert old.item_keys == keys and old.candidate_ids_P_list == labels
                for l in (0, 24, 45, 62):
                    ref = old.residuals_L_dict_PN[l]
                    assert (
                        torch.nn.functional.cosine_similarity(
                            ref, vec[l, :, 0].float()
                        ).min()
                        > 0.99
                    )
            save(dict(h=vec, keys=keys, labels=labels, positions=readpos), path)
            print("recorded", kind, first, flush=True)
    prompts = json.loads((ROOT / "artifacts/prompts.json").read_text())[:64]
    enc = [model.encode(p, max_length=128) for p in prompts]
    eligible = [
        (d, t)
        for d, ids in enumerate(enc)
        for t in torch.where(get_position_mask_with_early_skips(ids.shape[1], 16))[
            0
        ].tolist()
    ]
    order = torch.randperm(
        len(eligible), generator=torch.Generator().manual_seed(0)
    ).tolist()
    points = [eligible[i] for i in order[:16]]
    for d in sorted({d for d, s in points}):
        path = DEST / f"doc-{d:02d}.pt"
        if path.exists():
            continue
        ids, acts = record_activations(model, prompts[d], 128, layers)
        save(dict(ids=ids.cpu(), h=torch.stack([acts[l].cpu() for l in layers])), path)
    (DEST / "metadata.json").write_text(
        json.dumps(dict(model=MODEL, revision=REV, points=points, offsets=[1, 2, 4]))
    )
    print("complete", flush=True)


if __name__ == "__main__":
    with staged_dispatch(), torch.no_grad():
        collect()
