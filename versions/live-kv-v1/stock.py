"""Replay each swap separately with the upstream J++ runner and saved winning layers."""

import json
import sys
from contextlib import ExitStack
from unittest.mock import patch
import torch
from experiment import Run, NAMES, save, staged_dispatch
from workspace_lens.config import LensConfig, QWEN3_6_27B_RECIPE_READOUT_LAYERS
from workspace_lens.lenses.logit_lens import LogitLens
from workspace_lens.lenses.jacobian_lens import JacobianLens
from lens_evals.causal_evals.runner import SwapEvalRunner
from lens_evals.causal_evals.probe_swap import (
    PROBE_SWAP_SCALES,
    load_probe_swap_trials,
    probe_swap_formatting_token_ids,
    probe_swap_success_table,
    best_scale_rows,
)
import pandas as pd


class IncludeZero(SwapEvalRunner):
    """Separate adaptation. The only change is the list of edited prompt positions."""

    def _build_interventions(self, **kw):
        assert kw["positions"][0] == 1
        kw["positions"].insert(0, 0)
        return super()._build_interventions(**kw)


native_to = torch.Tensor.to


def staged_to(x, *args, **kwargs):
    # Route cross-card copies of the runner's atom vectors via host memory on PCIe.
    dest = args[0] if args else kwargs.get("device")
    if (
        x.is_cuda
        and isinstance(dest, torch.device)
        and dest.type == "cuda"
        and dest.index is not None
        and dest.index != x.device.index
    ):
        return native_to(x.cpu(), *args, **kwargs)
    return native_to(x, *args, **kwargs)


@torch.no_grad()
def evaluate(run):
    kind = run.kind
    if kind == "qwen":
        assert run.anchors == QWEN3_6_27B_RECIPE_READOUT_LAYERS
    layers = list(range(run.n))

    def config(arm):
        return LensConfig(
            hf_model_name=NAMES[kind],
            checkpoint_name=arm,
            lens_type=arm,
            source_layers=layers,
            d_model=run.dim,
        )

    lenses = {
        "jpp": JacobianLens(run.maps, config=config("jacobian")),
        "logit": LogitLens(layers, config=config("logit")),
    }
    fmt = probe_swap_formatting_token_ids(run.model)
    trials = load_probe_swap_trials(include_controls=False)
    assert len(trials) == 90
    args = dict(
        model=run.model,
        lenses=lenses,
        scales=PROBE_SWAP_SCALES,
        formatting_token_ids=fmt,
        max_seq_len=512,
    )
    out = run.out / "stock"
    out.mkdir(exist_ok=True)
    results = []
    for i, trial in enumerate(trials):
        file = out / f"{i:03d}.json"
        d = json.loads((run.out / "swap" / file.name).read_text())
        assert d["name"] == trial.name
        if not file.exists():
            clean = {}
            chosen = {k: set(d["selected"][k]["layers"]) for k in lenses}
            fixed = set(run.anchors)
            band = sorted(fixed | chosen["jpp"] | chosen["logit"])
            master = SwapEvalRunner(band_layers=band, **args)
            raw = master._clean_pass(trial.prompt, clean)
            assert torch.isfinite(raw.logits_V).all()
            total = run.model.encode(trial.prompt, max_length=512).size(1)
            entries = []
            for arm, pair in chosen.items():
                for method, sites in [
                    ("vanilla", fixed),
                    ("selected", pair),
                    ("union", fixed | pair),
                ]:
                    for first, cls in [(1, SwapEvalRunner), (0, IncludeZero)]:
                        runner = cls(band_layers=sorted(sites), **args)
                        for scale in PROBE_SWAP_SCALES:
                            r = runner.run_trial(
                                trial, arm, scale=scale, clean_cache=clean
                            )
                            if r is None:
                                continue
                            assert r.n_swap_positions == total - first
                            assert (
                                set(r.swapped_layers) | set(r.skipped_layers) == sites
                            )
                            prev = [
                                x
                                for x in d["rows"]
                                if x["arm"] == arm and x["variant"] == "main"
                            ]
                            if prev:
                                assert (
                                    r.clean_baseline_word_rank,
                                    r.clean_success_word_rank,
                                ) == (prev[0]["before"], prev[0]["prior"])
                            entries.append(
                                dict(
                                    item=trial.name,
                                    variant="main",
                                    lens=f"{arm}-{method}-start{first}",
                                    scale=scale,
                                    success_word_rank=r.success_word_rank,
                                    clean_baseline_word_rank=r.clean_baseline_word_rank,
                                    clean_success_word_rank=r.clean_success_word_rank,
                                    positions=r.n_swap_positions,
                                    layers=list(r.swapped_layers),
                                    skipped=list(r.skipped_layers),
                                    next_token=r.next_token,
                                )
                            )
            save(file, dict(item=trial.name, rows=entries))
        result = json.loads(file.read_text())
        assert result["item"] == trial.name
        results.extend(result["rows"])
        if i % 5 == 0:
            print(kind, i + 1, len(trials), len(results), flush=True)
    table = probe_swap_success_table(pd.DataFrame(results))
    assert len(table) == 48
    print(best_scale_rows(table).to_string(index=False), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    run = Run(sys.argv[1])
    with ExitStack() as stack:
        if run.kind == "qwen":
            stack.enter_context(staged_dispatch())
            stack.enter_context(patch.object(torch.Tensor, "to", staged_to))
        evaluate(run)
