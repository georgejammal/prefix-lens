"""Qwen swap at seven layers. Match fixed depths and restrict frozen votes by block type."""

import json
from collections import Counter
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

FOLDER = "type-swap-v1"


def plan(bank, full):
    fixed = QWEN3_6_27B_RECIPE_READOUT_LAYERS
    assert full == list(range(3, 63, 4)) and len(bank["coords"]) == 993
    assert bank["changed_ranks"] == 0
    sequence = [[l] for l in fixed] + [row[:2] for row in bank["coords"]]
    votes = Counter()
    for layers, r in zip(sequence, bank["ranks"], strict=True):
        if r <= 10:
            votes.update(dict.fromkeys(layers).keys())
    assert [list(p) for p in votes.most_common()] == bank["plans"]["all"]["vote_counts"]
    # Positive votes retain the existing tie-break. Unvoted layers follow in
    # first appearance order in the complete frozen readout bank.
    order = [l for l, n in votes.most_common()]
    order.extend(dict.fromkeys(l for row in sequence for l in row if l not in votes))
    assert len(order) == len(set(order))
    groups = {"fixed_linear": fixed, "fixed_full": [l - 1 for l in fixed]}
    for typ in ("linear", "full"):
        candidates = [l for l in order if (l in full) == (typ == "full")]
        groups["frequency_" + typ] = sorted(candidates[:7])
    for name, layers in groups.items():
        assert len(set(layers)) == 7 and all(
            (l in full) == name.endswith("full") for l in layers
        )
    return groups, [votes[l] for l in range(63)]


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
        groups, votes = plan(bank, run.blocks)
        clean = {}
        master = SwapEvalRunner(
            band_layers=sorted(set().union(*groups.values())), **args
        )
        raw = master._clean_pass(trial.prompt, clean)
        assert torch.isfinite(raw.logits_V).all()
        rows = []
        for method, band in groups.items():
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
                votes=votes,
                groups=groups,
                rows=rows,
            ),
        )
        print(
            "COMPLETE",
            n,
            trial.name,
            "fixed J++ rank changes",
            sum(
                r["rank"] != base[r["scale"]]["success_word_rank"]
                for r in rows
                if r["method"] == "fixed_linear"
            ),
            flush=True,
        )
    assert n == 67 and len(list(out.glob("*.json"))) == 67
    print("VERIFIED", n, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    run = Run("qwen")
    with staged_dispatch(), patch.object(torch.Tensor, "to", staged_to):
        evaluate(run)
