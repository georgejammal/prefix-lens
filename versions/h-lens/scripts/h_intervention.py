"""Rank intermediates under the same-position intervention, with positive retain sign."""

import argparse, fcntl, json, time
from pathlib import Path
import pandas as pd
import torch
import jpp_cli as cli
from h_prepare import metadata
from hlens.graph import TransportGraph
from lens_evals.readout_evals.readout_evals import (
    _item_readout_and_candidates,
    min_rank_over_candidates,
)
from lens_evals.readout_evals.readout_eval_scoring import pass_at_k_by_weighting
from workspace_lens import get_hf_model
from workspace_lens.utils import token_id_mask_Bool_V, vocab_size_of


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--root", default="..")
    p.add_argument("--split", choices=["fit", "held-out"], default="fit")
    a = p.parse_args()
    start = time.monotonic()
    root = Path(a.root).resolve()
    tag = a.model.split("/")[-1]
    dest = root / "results/P2" / tag
    if a.split == "held-out":
        dest = dest / "held-out"
    dest.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    guard = (dest / "run.lock").open("a")
    fcntl.flock(guard.fileno(), fcntl.LOCK_EX)
    if (dest / "result.json").exists():
        return
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = get_hf_model(a.model, attn_implementation="eager")
    model._hf_model.float().eval().requires_grad_(False)
    means = torch.load(root / "artifacts" / tag / "means.pt", weights_only=True)
    layers = sorted(means)
    _, items, excluded = cli.load_items_and_exclusions(
        model,
        eval_data_dir="data/jlens/evaluations",
        correctness_csv=str(root / "results/R1" / tag / "correctness.csv"),
        hf_model_name=a.model,
        layers=layers,
        readout_max_seq_len=512,
        items_spec=a.split + ":0",
    )
    mask = token_id_mask_Bool_V(excluded, vocab_size_of(model)).to(model.input_device)
    rows = []
    for item in items:
        read = _item_readout_and_candidates(model, item, 512)
        ids = read.input_ids_Int_1S
        s = read.readout_position
        if ids.shape[1] < 2:
            raise ValueError("single-token item requires special graph capture")
        for l in layers:
            g = TransportGraph(model, ids, l, skip=0)
            g.keep[:] = False
            g.keep[s] = True
            h = g.base[0, s]
            mu = means[l].to(h)
            true = g.G(h, s) - g.G(mu, s)
            first = g.derivatives(s).jvp(h, h - mu)
            for label, y in [("retain_vs_mean", true), ("local_true_J", first)]:
                logits = (
                    model.unembed(y[None]).float()[0].masked_fill(mask, -float("inf"))
                )
                for name, ids_for_word in read.candidate_ids_by_intermediate.items():
                    rows.append(
                        dict(
                            eval=item.eval_slug,
                            item=item.name,
                            intermediate=name,
                            layer=l,
                            lens=label,
                            rank=min_rank_over_candidates(logits, ids_for_word),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(dest / (a.split + "-ranks.csv.gz"), index=False)
    table = pass_at_k_by_weighting(df, [1, 10])
    table.to_csv(dest / (a.split + "-scores.csv"), index=False)
    (dest / "result.json").write_text(
        json.dumps(
            {
                **metadata(a.model, model, start, a),
                "n_items": len(items),
                "split": a.split + ":0",
                "target": "same-position final pre-normalization residual",
                "sign": "retain minus replace",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
