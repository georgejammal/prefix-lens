"""Replay the released J++ swap at seven frozen full-attention layers on Qwen."""

import json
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

FOLDER = "fixedkv7-swap-v1"
LAYERS = [7, 15, 23, 35, 39, 51, 55]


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
    assert set(LAYERS) <= set(run.blocks)
    runner = SwapEvalRunner(band_layers=LAYERS, **args)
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
        clean = {}
        raw = runner._clean_pass(trial.prompt, clean)
        assert torch.isfinite(raw.logits_V).all()
        positions = run.model.encode(trial.prompt, max_length=512).size(1) - 1
        rows = []
        for scale in PROBE_SWAP_SCALES:
            r = runner.run_trial(trial, "jpp", scale=scale, clean_cache=clean)
            assert (
                r is not None
                and r.n_swap_positions == positions == base[scale]["positions"]
            )
            assert sorted(r.swapped_layers) == LAYERS and not r.skipped_layers
            assert r.clean_baseline_word_rank == 1
            assert r.clean_success_word_rank == base[scale]["clean_success_word_rank"]
            rows.append(
                dict(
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
        save(path, dict(index=i, item=trial.name, source=trial.source, rows=rows))
        print("COMPLETE", n, trial.name, [r["rank"] for r in rows], flush=True)
    assert n == 67 and len(list(out.glob("*.json"))) == 67
    print("VERIFIED", n, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    run = Run("qwen")
    with staged_dispatch(), patch.object(torch.Tensor, "to", staged_to):
        evaluate(run)
