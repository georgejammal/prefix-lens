"""Paired layer-count experiment using the released J++ intermediate-swap runner."""

import hashlib
import json
import os
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import torch
from h_prepare import pinned_revision
from huggingface_hub import hf_hub_download
from lens_evals.causal_evals.probe_swap import (
    PROBE_SWAP_PATH,
    load_probe_swap_trials,
    probe_swap_formatting_token_ids,
    probe_swap_success_table,
)
from lens_evals.causal_evals.runner import SwapEvalRunner
from workspace_lens import get_hf_model
from workspace_lens.utils import load_lens_file


MODEL = "Qwen/Qwen3.6-27B"
MODEL_REV = "1cda14dd71a3f47115850eb790f416f165da1cb5"
LENS_REV = "237dab6ea0e611d964bf407f13ba1655f1a6ae43"
PROMPT_SHA = "a0edd27ca23f7b4d0fbe90448c2ddcc7457a3d812121bf024ed12a032ff86796"
GROUPS = {
    "seven": list(range(8, 57, 8)),
    "middle": list(range(16, 48)),
    "all": list(range(63)),
}
OUT = Path("../results/intermediate-swap-27b-s1").resolve()
STRENGTH = 1.0


# Compare fixed layer sets under the original intermediate-swap procedure.


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def summarize(records):
    rows = pd.DataFrame([row for item in records for row in item["rows"]])
    summary = probe_swap_success_table(rows)
    for cutoff in (1, 5):
        eligible = rows.clean_baseline_word_rank.eq(1)
        if cutoff == 5:
            eligible &= rows.clean_success_word_rank.gt(5)
        hits = rows[eligible].pivot(
            index="item", columns="lens", values="success_word_rank"
        )
        assert not hits.isna().any().any()
        for group in GROUPS:
            won = hits[group].le(cutoff)
            baseline = hits["seven"].le(cutoff)
            idx = summary.lens.eq(group)
            assert int(summary.loc[idx, f"top{cutoff}_trials"].item()) == len(hits)
            summary.loc[idx, f"top{cutoff}_gained_vs_seven"] = int(
                (won & ~baseline).sum()
            )
            summary.loc[idx, f"top{cutoff}_lost_vs_seven"] = int(
                (~won & baseline).sum()
            )
    rows.to_csv(OUT / "per-prompt.csv", index=False)
    summary.to_csv(OUT / "summary.csv", index=False)
    return summary


@torch.no_grad()
def main():
    OUT.mkdir(exist_ok=True, parents=True)
    checkpoints = OUT / "prompts"
    checkpoints.mkdir(exist_ok=True)
    assert hashlib.sha256(Path(PROBE_SWAP_PATH).read_bytes()).hexdigest() == PROMPT_SHA
    trials = load_probe_swap_trials(include_controls=False)
    assert len(trials) == len({trial.name for trial in trials}) == 90
    assert (
        torch.cuda.device_count() == 1
        and torch.cuda.get_device_properties(0).total_memory > 40 * 2**30
    )
    # This is the project's previously validated, single-GPU stock 27B execution path.
    # Accelerate streams host-resident block weights to the same GPU for computation.
    mapping = {
        "model.embed_tokens": 0,
        "model.rotary_emb": 0,
        "model.norm": 0,
        "lm_head": 0,
    }
    mapping.update(
        {f"model.layers.{layer}": 0 if layer < 24 else "cpu" for layer in range(64)}
    )
    print("Loading the pinned 27B model", flush=True)
    model = get_hf_model(
        MODEL,
        revision=MODEL_REV,
        attn_implementation="sdpa",
        device_map=mapping,
        offload_buffers=True,
    )
    model._hf_model.eval().requires_grad_(False)
    assert pinned_revision(MODEL, model) == MODEL_REV and model.n_layers == 64
    path = hf_hub_download(
        "koayon/jpp-lenses",
        "qwen3.6-27b/lens.pt",
        revision=LENS_REV,
        local_files_only=True,
    )
    lens = load_lens_file(path, hf_model_name=MODEL)
    assert list(lens.source_layers) == GROUPS["all"]
    formatting = probe_swap_formatting_token_ids(model)
    runners = {
        name: SwapEvalRunner(
            model,
            {"J++": lens},
            band_layers=layers,
            scales=[STRENGTH],
            max_seq_len=512,
            formatting_token_ids=formatting,
        )
        for name, layers in GROUPS.items()
    }
    print("Loaded model and lens. Starting the paired swaps.", flush=True)
    records = []
    for i, trial in enumerate(trials):
        checkpoint = checkpoints / f"{i:02d}.json"
        if checkpoint.exists():
            item = json.loads(checkpoint.read_text())
            assert item["item"] == trial.name
        else:
            clean_cache = {}
            runners["all"]._clean_pass(trial.prompt, clean_cache)
            rows = []
            for name, runner in runners.items():
                result = runner.run_trial(
                    trial, "J++", scale=STRENGTH, clean_cache=clean_cache
                )
                if result is None:
                    continue
                assert set(result.swapped_layers) | set(result.skipped_layers) == set(
                    GROUPS[name]
                )
                rows.append(
                    dict(
                        item=trial.name,
                        variant=trial.variant,
                        category=trial.category,
                        lens=name,
                        scale=STRENGTH,
                        **asdict(result),
                    )
                )
            if rows:
                assert len(rows) == len(GROUPS), (
                    f"Unequal trial coverage for {trial.name}"
                )
                assert (
                    len(
                        {
                            (
                                r["clean_baseline_word_rank"],
                                r["clean_success_word_rank"],
                                r["n_swap_positions"],
                            )
                            for r in rows
                        }
                    )
                    == 1
                )
            item = {"item": trial.name, "rows": rows}
            write_json(checkpoint, item)
            del clean_cache
        records.append(item)
        if i == 0 or (i + 1) % 10 == 0:
            print(
                f"Finished {i + 1}/{len(trials)} prompts across all three conditions",
                flush=True,
            )
    summary = summarize(records)
    write_json(
        OUT / "completed.json",
        dict(
            model=MODEL,
            model_revision=MODEL_REV,
            lens_revision=LENS_REV,
            prompt_sha256=PROMPT_SHA,
            groups=GROUPS,
            strength=STRENGTH,
            prompts=len(trials),
            unscoreable=[r["item"] for r in records if not r["rows"]],
            job=os.environ["SLURM_JOB_ID"],
            gpu=torch.cuda.get_device_name(0),
        ),
    )
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
