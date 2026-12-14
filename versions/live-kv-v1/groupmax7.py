"""Qwen J++ swap at one maximum-source-logit layer per nine-block group."""

import json
from math import isfinite
from unittest.mock import patch
import torch
from experiment import Run, NAMES, save, staged_dispatch
from stock import (
    staged_to,
    LensConfig,
    JacobianLens,
    SwapEvalRunner,
    PROBE_SWAP_SCALES,
    load_probe_swap_trials,
    probe_swap_formatting_token_ids,
    QWEN3_6_27B_RECIPE_READOUT_LAYERS,
)

FOLDER = "groupmax7-swap-v1"


def plan(bank):
    """Give both contributors the raw logit of each readout, before any ranking."""
    sites = [[l] for l in QWEN3_6_27B_RECIPE_READOUT_LAYERS] + [
        row[:2] for row in bank["coords"]
    ]
    scores = bank["raw_logits"]
    assert len(sites) == len(scores) == 1000 and all(isfinite(v) for v in scores)
    peaks = {}
    for j, (layers, score) in enumerate(zip(sites, scores, strict=True)):
        for role, l in enumerate(layers):
            # Strict comparison keeps the first occurrence on exact ties.
            if l not in peaks or score > peaks[l]["logit"]:
                peaks[l] = dict(layer=l, logit=score, list_id=j + 1, role=role)
    assert set(peaks) == set(range(63))
    groups = {}
    # Partition the 63 fitted block outputs into disjoint groups of nine.
    # Tie-break by earliest readout, then by role as in the global selector.
    for name, sign in [("current_first", 1), ("attention_first", -1)]:

        def key(layer):
            entry = peaks[layer]
            return (-entry["logit"], entry["list_id"], sign * entry["role"])

        groups[name] = [min(range(i, i + 9), key=key) for i in range(0, 63, 9)]
        assert [l // 9 for l in groups[name]] == list(range(7))
    return groups, [peaks[l] for l in range(63)]


@torch.no_grad()
def evaluate(run):
    out = run.out / FOLDER
    out.mkdir(exist_ok=True)
    cfg = LensConfig(
        hf_model_name=NAMES["qwen"],
        checkpoint_name="jpp",
        lens_type="jacobian",
        source_layers=list(range(run.n)),
        d_model=run.dim,
    )
    lens = JacobianLens(run.maps, config=cfg)
    args = dict(
        model=run.model,
        lenses={"jpp": lens},
        scales=PROBE_SWAP_SCALES,
        formatting_token_ids=probe_swap_formatting_token_ids(run.model),
        max_seq_len=512,
    )
    trials = load_probe_swap_trials(include_controls=False)
    assert len(trials) == 90 and run.anchors == QWEN3_6_27B_RECIPE_READOUT_LAYERS
    n = 0
    for i, trial in enumerate(trials):
        path = out / f"{i:03d}.json"
        prev = json.loads((run.out / "stock" / path.name).read_text())
        assert prev["item"] == trial.name
        base = {
            r["scale"]: r for r in prev["rows"] if r["lens"] == "jpp-vanilla-start1"
        }
        if not base or base[1.0]["clean_baseline_word_rank"] != 1:
            continue
        n += 1
        if path.exists():
            continue
        bank = json.loads((run.out / "selector-swap-v1" / path.name).read_text())
        assert bank["item"] == trial.name and trial.source == bank["source"]
        groups, peaks = plan(bank)
        clean = {}
        master = SwapEvalRunner(
            band_layers=sorted(set().union(*groups.values())), **args
        )
        raw = master._clean_pass(trial.prompt, clean)
        assert torch.isfinite(raw.logits_V).all()
        rows = []
        for method, band in groups.items():
            if method == "attention_first" and band == groups["current_first"]:
                continue
            runner = SwapEvalRunner(band_layers=band, **args)
            for scale in PROBE_SWAP_SCALES:
                r = runner.run_trial(trial, "jpp", scale=scale, clean_cache=clean)
                assert r is not None and r.n_swap_positions == bank["length"] - 1
                assert set(r.swapped_layers) == set(band) and not r.skipped_layers
                assert r.clean_baseline_word_rank == 1
                assert (
                    r.clean_success_word_rank == base[scale]["clean_success_word_rank"]
                )
                rows.append(
                    dict(
                        method=method,
                        scale=scale,
                        rank=r.success_word_rank,
                        prior=r.clean_success_word_rank,
                        positions=r.n_swap_positions,
                        layers=list(r.swapped_layers),
                        next_token=r.next_token,
                        logprob=r.success_logprob,
                        edit_norm_ratio=r.edit_norm_ratio,
                    )
                )
        save(
            path,
            dict(
                index=i,
                item=trial.name,
                source=trial.source,
                peaks=peaks,
                groups=groups,
                rows=rows,
            ),
        )
        print("COMPLETE", n, trial.name, groups["current_first"], len(rows), flush=True)
    assert n == 67 and len(list(out.glob("*.json"))) == 67
    print("VERIFIED", n, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    run = Run("qwen")
    with staged_dispatch(), patch.object(torch.Tensor, "to", staged_to):
        evaluate(run)
