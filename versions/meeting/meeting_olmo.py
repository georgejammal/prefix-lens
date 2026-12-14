"""Apply the fixed fractional-weakening lens to OLMo with its released maps and own graded cohort."""

import gc
import json
import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
import jpp_cli
from component_score import interval, macro, load
from depth_common import ROOT
from h_prepare import pinned_revision
from lens_evals.readout_evals.readout_evals import _item_readout_and_candidates
from workspace_lens import get_hf_model
from workspace_lens.utils import load_lens_file
from meeting_collect import collect_batch
from meeting_score import score_layer

MODEL = "allenai/Olmo-3-7B-Instruct"
REV = "6e5971d9eba42665f5bd5a0fcf047f299ce1dccc"
TAG = MODEL.split("/")[-1]
PAPER = list(range(4, 29, 4))
DEST = ROOT / "results/meeting-olmo-v1"
METHODS = ("J++", "single-score")


def open_model():
    model = get_hf_model(
        MODEL, revision=REV, attn_implementation="sdpa", device_map={"": 0}
    )
    assert pinned_revision(MODEL, model) == REV and model._logit_softcap is None
    return model


def items_for(model):
    _, items, excluded = jpp_cli.load_items_and_exclusions(
        model,
        eval_data_dir="data/jlens/evaluations",
        correctness_csv=str(ROOT / "results/R1" / TAG / "correctness.csv"),
        hf_model_name=MODEL,
        layers=PAPER,
        readout_max_seq_len=512,
        items_spec="held-out:0",
    )
    assert len(items) == 227 and len(set((i.eval_slug, i.name) for i in items)) == 227
    entries = []
    for item in items:
        s = _item_readout_and_candidates(model, item, 512)
        entries.append(
            (
                item.eval_slug,
                item.name,
                s.input_ids_Int_1S[0, : s.readout_position + 1].tolist(),
                s.candidate_ids_by_intermediate,
            )
        )
    return entries, excluded


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    model = open_model()
    entries, excluded = items_for(model)
    data = []
    for start in range(0, len(entries), 4):
        path = DEST / f"gradient-{start:03d}.pt"
        group = entries[start : start + 4]
        if not path.exists():
            h, g, y, _ = collect_batch(model, [e[2] for e in group])
            tmp = path.with_suffix(".tmp")
            torch.save(dict(h=h, g=g, y=y, keys=[e[:2] for e in group]), tmp)
            tmp.replace(path)
        batch = load(path)
        assert batch["keys"] == [e[:2] for e in group]
        data.append(batch)
        if start % 32 == 0:
            print("collected", start + len(group), flush=True)
    head = model._lm_head
    norm = model._final_norm
    del model
    gc.collect()
    torch.cuda.empty_cache()

    def decode(x):
        return head(norm(x.to(head.weight.dtype)))

    h = torch.cat([v["h"] for v in data], dim=1)
    g = torch.cat([v["g"] for v in data], dim=1)
    greedy = torch.cat([v["y"] for v in data]).tolist()
    source = hf_hub_download(
        "danorel/Olmo-3-7B-Instruct-jpp-lens",
        "Olmo-3-7B-Instruct_jpp_lens.pt",
        revision="fd8f1d4e89e32081c722442d784bda70bf15170e",
        local_files_only=True,
    )
    lens = load_lens_file(source, hf_model_name=MODEL)
    layers = sorted(l for l in lens.source_layers if l < h.shape[0])
    assert set(PAPER) <= set(layers)
    pairs, owners, ids, absent = [], [], [], []
    for i, (task, item, prefix, labels) in enumerate(entries):
        for word, variant in labels.items():
            pairs.append((task, item, word))
            owners.append(i)
            ids.append(variant)
            absent.append(set(variant).isdisjoint([*prefix, greedy[i]]))
    width = max(map(len, ids))
    tokens = torch.tensor([v + [v[0]] * (width - len(v)) for v in ids], device="cuda")
    owners = torch.tensor(owners, device="cuda")
    bad = torch.tensor(sorted(excluded), device="cuda")
    table = pd.DataFrame(pairs, columns=["task", "item", "intermediate"])
    ix = pd.MultiIndex.from_frame(table)
    weight = head.weight.detach().float()
    for l in layers:
        p = DEST / f"layer-{l:02d}.npz"
        if p.exists():
            continue
        with torch.inference_mode():
            vals = score_layer(
                h[l].cuda().float(),
                g[l].cuda(),
                weight,
                lens.jacobians_L_dict_FN[l].cuda().float(),
                decode,
                bad,
                owners,
                tokens,
            )
        tmp = p.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **vals)
        tmp.replace(p)
        print("scored", l, flush=True)
    archive = pd.read_csv(ROOT / "results/R6" / TAG / "held-out-ranks.csv.gz").rename(
        columns={"eval": "task"}
    )
    groups = {}
    for name, which in (("seven", PAPER), ("all_available", layers)):
        cubes = [np.load(DEST / f"layer-{l:02d}.npz") for l in which]
        ranks = np.stack([c["ranks"] for c in cubes])
        groups[name] = {"layers": which}
        for k in (5, 10):
            hits = pd.DataFrame(ranks.min(0).T <= k, index=ix, columns=METHODS)
            exact = np.stack([c["exact"] for c in cubes]).min(0).T <= k
            out = {
                "explicit_topk_pct": (
                    100 * macro(pd.DataFrame(exact, index=ix, columns=METHODS))
                ).to_dict()
            }
            if which == PAPER:
                for label in ("Jpp", "Tuned", "logit"):
                    a = (
                        archive.query("lens==@label")
                        .pivot(
                            index=["task", "item", "intermediate"],
                            columns="layer",
                            values="rank",
                        )
                        .reindex(ix)[which]
                    )
                    assert a.notna().all().all()
                    if label == "Jpp":
                        out["archived_Jpp_layer_hit_agreement"] = float(
                            np.mean((a.to_numpy().T <= k) == (ranks[:, 0] <= k))
                        )
                    hits["archived_" + label] = a.min(axis=1) <= k
            for subset, mask in (
                ("all", np.ones(len(ix), dtype=bool)),
                ("unspoken", np.asarray(absent)),
            ):
                group = hits.loc[mask]
                items = group.groupby(level=["task", "item"]).mean()
                scores = 100 * macro(group)
                out[subset] = dict(
                    items=len(items),
                    targets=len(group),
                    recall_pct=scores.to_dict(),
                    delta_pp=scores["single-score"] - scores["J++"],
                    paired_ci95_pp=interval(items, "single-score"),
                    per_task_pct=(100 * items.groupby(level="task").mean()).to_dict(
                        "index"
                    ),
                )
            groups[name][k] = out
    peaks = np.stack([np.load(DEST / f"layer-{l:02d}.npz")["peaks"] for l in layers])
    table["unspoken"] = absent
    table["peak_score_layer"] = np.asarray(layers)[peaks.argmax(axis=0)]
    table.to_csv(DEST / "targets.csv", index=False)
    p = DEST / "summary.tmp"
    p.write_text(
        json.dumps(
            dict(model=MODEL, items=len(entries), targets=len(ix), scores=groups),
            indent=2,
        )
    )
    p.replace(DEST / "summary.json")
    print("finished", groups["seven"][10]["all"]["recall_pct"], flush=True)


if __name__ == "__main__":
    main()
