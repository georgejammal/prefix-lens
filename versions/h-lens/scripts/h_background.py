"""Secondary background-logit correction to J++, with fit-only selection."""

import argparse, json, time
from pathlib import Path
import pandas as pd
import torch
import jpp_cli as cli
from hlens.cache import readout_cache
from h_bootstrap import summarize
from h_prepare import metadata
from lens_evals.readout_evals.readout_evals import min_rank_over_candidates
from lens_evals.readout_evals.readout_eval_scoring import pass_at_k_over_layers
from workspace_lens import get_hf_model
from workspace_lens.utils import (
    load_lens_file,
    record_activations,
    get_position_mask_with_early_skips,
    token_id_mask_Bool_V,
    vocab_size_of,
)


@torch.no_grad()
def moments(model, jpp, prompts, layers, excluded):
    size = vocab_size_of(model)
    device = model.input_device
    sums = {l: torch.zeros(size, dtype=torch.float64, device=device) for l in layers}
    squares = {l: torch.zeros_like(sums[l]) for l in layers}
    n = 0
    for text in prompts:
        ids, act = record_activations(model, text, 128, layers)
        keep = get_position_mask_with_early_skips(ids.shape[1], 16).to(device)
        n += int(keep.sum())
        for l in layers:
            for z in jpp.transport(act[l][keep].float(), l).split(48):
                logits = model.unembed(z).float()
                sums[l] += logits.sum(0)
                squares[l] += logits.square().sum(0)
    mean = {l: (sums[l] / n).float() for l in layers}
    sig = {
        l: (squares[l] / n - (sums[l] / n).square()).clamp_min(0).sqrt().float()
        for l in layers
    }
    masked = token_id_mask_Bool_V(excluded, size).to(device)
    sig = {
        l: v.clamp_min(v[~masked].quantile(0.1).clamp_min(1e-6)) for l, v in sig.items()
    }
    return {l: (mean[l].cpu(), sig[l].cpu()) for l in layers}, n


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("stage", choices=["select", "test"])
    p.add_argument("--root", default="..")
    a = p.parse_args()
    root = Path(a.root).resolve()
    tag = a.model.split("/")[-1]
    start = time.monotonic()
    out = root / "artifacts" / tag
    dest = root / "results" / "bias" / tag
    dest.mkdir(parents=True, exist_ok=True)
    lockfile = dest / "locked.json"
    split = "fit" if a.stage == "select" else "held-out"
    if a.stage == "select" and lockfile.exists():
        raise FileExistsError("secondary candidate already locked")
    if (
        a.stage == "test"
        and not (root / "results/selection" / tag / "locked.json").exists()
    ):
        raise ValueError(
            "complete the primary candidate lock before opening held-out ranks"
        )
    model = get_hf_model(a.model, attn_implementation="sdpa")
    model._hf_model.eval().requires_grad_(False)
    jpp = load_lens_file(str(out / "Jpp.pt"), hf_model_name=a.model)
    jpp.move_parameters_to_device(model.input_device)
    layers = jpp.source_layers
    _, items, excluded = cli.load_items_and_exclusions(
        model,
        eval_data_dir="data/jlens/evaluations",
        correctness_csv=str(root / "results/R1" / tag / "correctness.csv"),
        hf_model_name=a.model,
        layers=layers,
        readout_max_seq_len=512,
        items_spec=split + ":0",
    )
    resid = readout_cache(
        cli.readout_runner(model, layers=layers, max_seq_len=512),
        items,
        out / (split + "-residuals.pt"),
        a.model,
    )
    mask = token_id_mask_Bool_V(excluded, vocab_size_of(model)).to(model.input_device)
    if a.stage == "select":
        options = [
            (alpha, gamma)
            for alpha in (0.0, 0.25, 0.5, 0.75, 1.0)
            for gamma in (0.0, 0.5)
        ]
        bg, n = moments(
            model,
            jpp,
            json.loads((root / "artifacts/prompts.json").read_bytes())[:64],
            layers,
            excluded,
        )
        torch.save({"moments": bg, "positions": n}, out / "background.pt")
    else:
        lock = json.loads(lockfile.read_text())
        chosen = tuple(lock["choice"])
        options = list(dict.fromkeys([(0.0, 0.0), chosen]))
        if set(map(tuple, lock["keys"])) & set(resid.item_keys):
            raise ValueError("split overlap")
        bg = torch.load(out / "background.pt", weights_only=True)["moments"]
    rows = []

    def key(o):
        return f"alpha{o[0]}_gamma{o[1]}"

    for l in layers:
        mu, sigma = (x.to(model.input_device) for x in bg[l])
        for i, (task, item) in enumerate(resid.item_keys):
            x = resid.residuals_L_dict_PN[l][i : i + 1].to(model.input_device)
            logits = model.unembed(jpp.transport(x, l)).float()[0]
            for alpha, gamma in options:
                z = (logits - alpha * mu) / (sigma.sqrt() if gamma == 0.5 else 1)
                z = z.masked_fill(mask, -float("inf"))
                for term, ids in resid.candidate_ids_P_list[i].items():
                    rows.append(
                        dict(
                            eval=task,
                            item=item,
                            intermediate=term,
                            layer=l,
                            lens=key((alpha, gamma)),
                            n_candidates=len(ids),
                            rank=min_rank_over_candidates(z, ids),
                        )
                    )
    df = pd.DataFrame(rows)
    if a.stage == "select":
        scores = pass_at_k_over_layers(df, [10])
        macro = scores.query('eval=="macro"').set_index("lens").pass_at_k
        if macro.isna().any():
            raise ValueError("missing macro task")
        choice = min(options, key=lambda o: (-macro[key(o)], o[1], o[0]))
        with lockfile.open("x") as f:
            json.dump(
                {
                    "model": a.model,
                    "choice": choice,
                    "keys": resid.item_keys,
                    "n_fit_positions": n,
                },
                f,
                indent=2,
            )
        scores.to_csv(dest / "fit-scores.csv", index=False)
    else:
        j = df[df.lens == key((0.0, 0.0))].assign(lens="Jpp")
        h = df[df.lens == key(chosen)].assign(lens="Background_Jpp")
        df = pd.concat([j, h], ignore_index=True)
        summarize(df, references=["Jpp"]).to_csv(dest / "summary.csv", index=False)
    df.to_csv(dest / (split + "-ranks.csv.gz"), index=False)
    (dest / (a.stage + "-result.json")).write_text(
        json.dumps(
            {**metadata(a.model, model, start, a), "n_items": len(items)}, indent=2
        )
    )


if __name__ == "__main__":
    main()
