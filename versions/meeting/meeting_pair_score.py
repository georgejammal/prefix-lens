"""Evaluate component-specific concept readouts and the paired factorial interventions."""

import argparse
import json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from component_score import load, macro, interval
from depth_common import ROOT, PAPER, make_decoder
from meeting_math import ranked_targets
from meeting_olmo import open_model, items_for, PAPER as OLMO_PAPER, MODEL
from workspace_lens.utils import load_lens_file

NAMES = ("J++", "single-score", "head", "neuron", "head+neuron")


def decoder_and_lens(kind):
    if kind == "olmo":
        model = open_model()
        _, bad = items_for(model)
        head, norm = model._lm_head, model._final_norm
        del model
        decode = lambda x: head(norm(x.to(head.weight.dtype)))
        weight = head.weight.float()
        p = hf_hub_download(
            "danorel/Olmo-3-7B-Instruct-jpp-lens",
            "Olmo-3-7B-Instruct_jpp_lens.pt",
            revision="fd8f1d4e89e32081c722442d784bda70bf15170e",
            local_files_only=True,
        )
        maps = load_lens_file(p, hf_model_name=MODEL).jacobians_L_dict_FN
        paper = OLMO_PAPER
    else:
        decode, spec = make_decoder()
        bad = spec["excluded"]
        with safe_open(spec["head_shard"], framework="pt", device="cpu") as f:
            weight = f.get_tensor(spec["head_key"]).to("cuda", torch.float32)
        p = hf_hub_download(
            "koayon/jpp-lenses",
            "qwen3.6-27b/lens.pt",
            revision="237dab6ea0e611d964bf407f13ba1655f1a6ae43",
            local_files_only=True,
        )
        maps = load(p)["parameters"]["jacobians"]
        paper = PAPER
    return decode, weight, torch.tensor(sorted(bad), device="cuda"), maps, paper


def layer_scores(rows, l, head, matrix, decode, bad, owners, ids):
    h = torch.stack([r["h"][l] for r in rows]).to("cuda", torch.float32)
    g = torch.stack([r["g"][l] for r in rows]).to("cuda", torch.float32)
    delta = torch.stack([r["delta"][l] for r in rows], dim=1).to("cuda", torch.float32)
    views = torch.cat((h[None], delta), dim=0)
    all_scores = torch.empty((4, len(rows), len(head)), device="cuda")
    for start in range(0, len(head), 4096):
        dirs = F.normalize(head[start : start + 4096] @ matrix, dim=1)
        all_scores[:, :, start : start + len(dirs)] = F.linear(views, dirs).clamp_min_(
            0
        ) * F.linear(g, dirs)

    def ranks(values):
        rank, top, _ = ranked_targets(values, bad, owners, ids)
        found = (top[owners, :, None] == ids[:, None, :]).any(-1)
        exact = torch.where(found.any(1), found.int().argmax(1) + 1, 11)
        return rank.cpu().numpy(), exact.byte().cpu().numpy()

    records = [ranks(decode(h @ matrix.T))] + [ranks(vals) for vals in all_scores]
    return np.stack([x[0] for x in records]), np.stack([x[1] for x in records])


def causal_tables(rows, dest):
    effects, links = [], []
    for r in rows:
        for l, m in enumerate(r["metrics"]):
            j, k, c, edge, cedge, hcos, zcos, nheads, nneurons = m
            links.append(
                [
                    r["task"],
                    r["item"],
                    l,
                    r["layer_types"][l],
                    j,
                    k,
                    c,
                    edge,
                    cedge,
                    hcos,
                    zcos,
                    nheads,
                    nneurons,
                ]
            )
        l = r["tested_layer"]
        clean, head, neuron, both, control_neuron, control_both = r["effects"]
        effects.append(
            dict(
                task=r["task"],
                item=r["item"],
                layer=l,
                layer_type=r["layer_types"][l],
                head_id=r["metrics"][l][0],
                neuron_id=r["metrics"][l][1],
                control_id=r["metrics"][l][2],
                greedy_id=r["y"],
                clean=clean,
                head_off=head,
                neuron_off=neuron,
                both_off=both,
                matched_neuron_off=control_neuron,
                matched_both_off=control_both,
                clean_batch_drift=r["clean_batch_logp_drift"],
                head_loss=clean - head,
                neuron_loss=clean - neuron,
                joint_loss=clean - both,
                interaction=clean - head - neuron + both,
                matched_interaction=clean - head - control_neuron + control_both,
            )
        )
    pd.DataFrame(
        links,
        columns=[
            "task",
            "item",
            "layer",
            "layer_type",
            "head_id",
            "neuron_id",
            "control_id",
            "edge",
            "control_edge",
            "residual_replay_cosine",
            "neuron_replay_cosine",
            "heads_screened",
            "neurons_screened",
        ],
    ).to_csv(dest / "links.csv.gz", index=False)
    df = pd.DataFrame(effects)
    df["abs_interaction"] = df.interaction.abs()
    df["matched_abs_interaction"] = df.matched_interaction.abs()
    df.to_csv(dest / "factorial.csv", index=False)
    cf = df.set_index(["task", "item"])
    cols = [
        "head_loss",
        "neuron_loss",
        "joint_loss",
        "interaction",
        "matched_interaction",
        "abs_interaction",
        "matched_abs_interaction",
    ]
    comp = cf[["abs_interaction", "matched_abs_interaction"]].rename(
        columns={"matched_abs_interaction": "J++"}
    )
    # component_score.interval expects percent-scaled recall; undo that scale for log probability.
    ci = (np.asarray(interval(comp, "abs_interaction")) / 100).tolist()
    return dict(
        items=len(df),
        layers_tested=int(df.layer.nunique()),
        macro_mean_logprob=cf[cols].groupby(level="task").mean().mean().to_dict(),
        abs_interaction_minus_matched_ci95_logprob=ci,
        max_abs_clean_batch_drift=float(df.clean_batch_drift.max()),
        per_task_logprob=cf[cols].groupby(level="task").mean().to_dict("index"),
        tested_per_layer=df.groupby("layer").size().to_dict(),
        per_block_type_logprob=df.groupby("layer_type")[cols].mean().to_dict("index"),
    )


def main(kind):
    src = ROOT / ("artifacts/meeting-pairs-" + kind + "-v1")
    dest = ROOT / ("results/meeting-pairs-" + kind + "-v1")
    dest.mkdir(exist_ok=True, parents=True)
    assert (src / "done").is_file()
    rows = [load(p) for p in sorted(src.glob("item-*.pt"))]
    assert len(rows) == (227 if kind == "olmo" else 329)
    assert len(set((r["task"], r["item"]) for r in rows)) == len(rows)
    caus = causal_tables(rows, dest)
    (dest / "causal.json").write_text(json.dumps(caus, indent=2))
    pairs, owners, variants, absent = [], [], [], []
    for i, r in enumerate(rows):
        for w, ids in r["labels"].items():
            pairs.append((r["task"], r["item"], w))
            owners.append(i)
            variants.append(ids)
            absent.append(set(ids).isdisjoint([*r["prefix"], r["y"]]))
    ix = pd.MultiIndex.from_tuples(pairs, names=["task", "item", "intermediate"])
    width = max(map(len, variants))
    ids = torch.tensor([v + [v[0]] * (width - len(v)) for v in variants], device="cuda")
    owners = torch.tensor(owners, device="cuda")
    decode, weight, bad, maps, paper = decoder_and_lens(kind)
    layers = sorted(l for l in maps if l < rows[0]["h"].shape[0] - 1)
    assert set(paper) <= set(layers)
    for l in layers:
        p = dest / f"layer-{l:02d}.npz"
        if p.is_file():
            continue
        ranks, exact = layer_scores(
            rows, l, weight, maps[l].to("cuda", torch.float32), decode, bad, owners, ids
        )
        tmp = p.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, ranks=ranks, exact=exact)
        tmp.replace(p)
        print("component ranks", kind, l, flush=True)
    long = []
    for l in layers:
        with np.load(dest / f"layer-{l:02d}.npz") as data:
            for k in (5, 10):
                per_item = (
                    pd.DataFrame(data["ranks"].T <= k, index=ix, columns=NAMES)
                    .groupby(level=["task", "item"])
                    .mean()
                )
                per_task = 100 * per_item.groupby(level="task").mean()
                for task, values in [("macro", per_task.mean()), *per_task.iterrows()]:
                    for method, value in values.items():
                        long.append(
                            (l, rows[0]["layer_types"][l], k, task, method, value)
                        )
    pd.DataFrame(
        long, columns=["layer", "layer_type", "k", "task", "method", "recall_pct"]
    ).to_csv(dest / "per-layer.csv", index=False)
    report = {}
    for name, which in (("seven", paper), ("all_available", layers)):
        ds = [np.load(dest / f"layer-{l:02d}.npz") for l in which]
        rank = np.stack([d["ranks"] for d in ds]).min(0).T
        exact = np.stack([d["exact"] for d in ds]).min(0).T
        result = {"layers": which}
        for k in (5, 10):
            hits = pd.DataFrame(rank <= k, index=ix, columns=NAMES)
            result[k] = {
                "explicit_topk_pct": (
                    100 * macro(pd.DataFrame(exact <= k, index=ix, columns=NAMES))
                ).to_dict()
            }
            for subset, mask in (
                ("all", np.ones(len(ix), dtype=bool)),
                ("unspoken", np.asarray(absent)),
            ):
                group = hits.loc[mask]
                per = group.groupby(level=["task", "item"]).mean()
                scores = 100 * macro(group)
                against_single = per[["single-score", "head+neuron"]].rename(
                    columns={"single-score": "J++"}
                )
                result[k][subset] = dict(
                    items=len(per),
                    targets=len(group),
                    recall_pct=scores.to_dict(),
                    pair_minus_Jpp_ci95_pp=interval(per, "head+neuron"),
                    pair_minus_single_ci95_pp=interval(against_single, "head+neuron"),
                    per_task_pct=(100 * per.groupby(level="task").mean()).to_dict(
                        "index"
                    ),
                )
        report[name] = result
    tmp = dest / "summary.tmp"
    tmp.write_text(json.dumps(dict(model=kind, causal=caus, scores=report), indent=2))
    tmp.replace(dest / "summary.json")
    print(
        "finished", kind, report["all_available"][10]["all"]["recall_pct"], flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=("olmo", "qwen"))
    with torch.inference_mode():
        main(p.parse_args().kind)
