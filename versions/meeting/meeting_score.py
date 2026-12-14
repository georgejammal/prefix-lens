"""Test the fixed lens on the released held-out cohort, keep seven- and 63-layer comparisons."""

import json
import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open

from depth_common import ROOT, PAPER, make_decoder
from component_score import interval, load, macro
from meeting_math import direction_scores, ranked_targets

SOURCE = ROOT / "artifacts/meeting-lens-v1"
REF = ROOT / "artifacts/component-readouts-v1"
DEST = ROOT / "results/meeting-lens-v1"
METHODS = ("J++", "single-score")


def cohort():
    pairs, owners, tokens, absent, keys = [], [], [], [], []
    hs, gs = [], []
    greedy_hits = 0
    min_cos = 1.0
    for path in sorted(SOURCE.glob("eval-*.pt")):
        batch, ref = load(path), load(REF / path.name)
        assert batch["keys"] == ref["keys"]
        hs.append(batch["h"])
        gs.append(batch["g"])
        greedy_hits += batch["greedy_agreement"]
        min_cos = min(min_cos, batch["min_cos"])
        for key, labels, prefix, y in zip(
            ref["keys"],
            ref["labels"],
            ref["prefixes"],
            batch["greedy"].tolist(),
            strict=True,
        ):
            idx = len(keys)
            keys.append(key)
            for word, variants in labels.items():
                pairs.append((*key, word))
                owners.append(idx)
                tokens.append(variants)
                absent.append(set(variants).isdisjoint([*prefix, y]))
    frame = pd.DataFrame(pairs, columns=["task", "item", "intermediate"])
    archived = pd.read_csv(ROOT / "results/component-readouts-v1/targets.csv").query(
        "split=='eval'"
    )
    assert frame.equals(archived[list(frame.columns)].reset_index(drop=True))
    assert len(keys) == len(set(keys)) == 329 and len(tokens) == 526
    width = max(map(len, tokens))
    padded = [v + [v[0]] * (width - len(v)) for v in tokens]
    return (
        torch.cat(hs, dim=1),
        torch.cat(gs, dim=1),
        frame,
        torch.tensor(owners, device="cuda"),
        torch.tensor(padded, device="cuda"),
        np.array(absent),
        greedy_hits,
        min_cos,
    )


def score_layer(hidden, gradient, head, matrix, decode, excluded, owners, tokens):
    # Blocking by vocabulary avoids materializing a vocabulary by model-width matrix per layer.
    score = torch.empty(len(hidden), len(head), device="cuda")
    for start in range(0, len(head), 4096):
        block = head[start : start + 4096]
        score[:, start : start + len(block)] = direction_scores(
            hidden, gradient, block, matrix
        )
    rank, ids, peaks = ranked_targets(score, excluded, owners, tokens)
    explicit = (ids[owners, :, None] == tokens[:, None, :]).any(-1)
    single_exact = torch.where(explicit.any(1), explicit.int().argmax(1) + 1, 11)
    jj = decode(hidden @ matrix.T)
    base, base_ids, _ = ranked_targets(jj, excluded, owners, tokens)
    selected = (base_ids[owners, :, None] == tokens[:, None, :]).any(-1)
    base_exact = torch.where(selected.any(1), selected.int().argmax(1) + 1, 11)
    return dict(
        ranks=torch.stack((base, rank)).cpu().numpy(),
        exact=torch.stack((base_exact, single_exact)).byte().cpu().numpy(),
        peaks=peaks.cpu().numpy(),
        ids=ids.int().cpu().numpy(),
    )


def summarize(frame, absent, greedy_hits, min_cos):
    saved = [np.load(DEST / f"layer-{l:02d}.npz") for l in range(63)]
    ranks = np.stack([x["ranks"] for x in saved])
    exact = np.stack([x["exact"] for x in saved])
    peaks = np.stack([x["peaks"] for x in saved])
    index = pd.MultiIndex.from_frame(frame)
    depth = {}
    for method in ("J++", "Logit", "Tuned"):
        with np.load(ROOT / "results/depth-grid" / (method + ".npz")) as ref:
            assert np.array_equal(ref["pairs"], frame.to_numpy(dtype=str))
            real = ref["points"][:, 0] == "real"
            assert ref["points"][real, 1].astype(int).tolist() == list(range(63))
            depth[method] = ref["ranks"][real]
    agreement = {
        k: float(np.mean((ranks[:, 0] <= k) == (depth["J++"] <= k))) for k in (5, 10)
    }
    if min(agreement.values()) < 0.99:
        raise ValueError(f"J++ baseline replay agreement {agreement}")
    result = dict(
        model="Qwen/Qwen3.6-27B",
        items=329,
        targets=526,
        greedy_matches=greedy_hits,
        min_state_cosine=min_cos,
        baseline_agreement=agreement,
        scores={},
    )
    for name, layers in (("seven", PAPER), ("all63", list(range(63)))):
        result["scores"][name] = {}
        for k in (5, 10):
            hits = pd.DataFrame(
                ranks[layers].min(0).T <= k, index=index, columns=METHODS
            )
            for m in ("Logit", "Tuned"):
                hits[m] = depth[m][layers].min(0) <= k
            defaults = ranks[layers].min(0) <= k
            exact_hits = exact[layers].min(0) <= k
            all_exact = pd.DataFrame(exact_hits.T, index=index, columns=METHODS)
            record = dict(
                subsets={},
                exact_topk_recall_pct=(100 * macro(all_exact)).to_dict(),
                pairs_changed_by_tie_rule=dict(
                    zip(METHODS, np.sum(defaults != exact_hits, axis=1).tolist())
                ),
            )
            for subset, mask in (
                ("all", np.ones(len(frame), dtype=bool)),
                ("unspoken", absent),
            ):
                chosen = hits.loc[mask]
                items = chosen.groupby(level=["task", "item"]).mean()
                overall = 100 * macro(chosen)
                record["subsets"][subset] = dict(
                    items=len(items),
                    targets=len(chosen),
                    recall_pct=overall.to_dict(),
                    delta_pp=float(overall["single-score"] - overall["J++"]),
                    paired_ci95_pp=interval(items, "single-score"),
                    per_task_pct=(100 * items.groupby(level="task").mean()).to_dict(
                        "index"
                    ),
                )
            result["scores"][name][k] = record
    details = frame.copy()
    details["unspoken"] = absent
    details["peak_score_layer"] = np.argmax(peaks, axis=0)
    details["peak_score"] = np.max(peaks, axis=0)
    details["rank_at_peak_capped11"] = ranks[
        details.peak_score_layer.to_numpy(), 1, np.arange(len(frame))
    ]
    details["best_rank_capped11"] = ranks[:, 1].min(axis=0)
    details["J++_best_rank_capped11"] = ranks[:, 0].min(axis=0)
    details.to_csv(DEST / "targets.csv", index=False)
    tmp = DEST / "summary.tmp"
    tmp.write_text(json.dumps(result, indent=2))
    tmp.replace(DEST / "summary.json")
    print(
        json.dumps(
            {
                key: d[10]["subsets"]["all"]["recall_pct"]
                for key, d in result["scores"].items()
            }
        ),
        flush=True,
    )


def main():
    assert (SOURCE / "done").is_file()
    DEST.mkdir(parents=True, exist_ok=True)
    h, g, frame, owners, tokens, absent, greedy_hits, min_cos = cohort()
    decoder, spec = make_decoder()
    excluded = torch.tensor(spec["excluded"], device="cuda")
    assert len(excluded) == 6116
    with safe_open(spec["head_shard"], framework="pt", device="cpu") as f:
        head = f.get_tensor(spec["head_key"]).to("cuda", torch.float32)
    path = hf_hub_download(
        "koayon/jpp-lenses",
        "qwen3.6-27b/lens.pt",
        revision="237dab6ea0e611d964bf407f13ba1655f1a6ae43",
        local_files_only=True,
    )
    maps = load(path)["parameters"]["jacobians"]
    for l in range(63):
        dest = DEST / f"layer-{l:02d}.npz"
        if dest.exists():
            continue
        values = score_layer(
            h[l].to("cuda", torch.float32),
            g[l].cuda(),
            head,
            maps[l].to("cuda", torch.float32),
            decoder,
            excluded,
            owners,
            tokens,
        )
        tmp = dest.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **values)
        tmp.replace(dest)
        print("scored layer", l, flush=True)
    summarize(frame, absent, greedy_hits, min_cos)


if __name__ == "__main__":
    with torch.inference_mode():
        main()
