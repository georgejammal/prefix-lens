"""Measure displacement and quadratic-term concentration on the WikiText pilot positions."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from h_full import compute_batch
from hlens.graph import TransportGraph
from lens_evals.readout_evals.readout_eval_items import non_semantic_token_ids
from workspace_lens import get_hf_model
from workspace_lens.utils import record_activations, vocab_size_of


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    args = parser.parse_args()
    root = Path("..").resolve()
    tag = args.model.split("/")[-1]
    dest = root / "results/P6" / tag
    norms = pd.read_csv(dest / "norms.csv")
    means = torch.load(root / "artifacts" / tag / "means.pt", weights_only=True)
    layers = sorted(means)
    wiki = json.loads((root / "artifacts/prompts.json").read_text())
    calibration = json.loads((root / "results/P1" / tag / "result.json").read_text())[
        "calibration"
    ]
    model = get_hf_model(args.model, attn_implementation="eager")
    model._hf_model.float().eval().requires_grad_(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    excluded = non_semantic_token_ids(model.tokenizer, vocab_size=vocab_size_of(model))
    positions = norms[["doc", "position"]].drop_duplicates().reset_index(drop=True)
    positions["nonsemantic"] = False
    vectors = {layer: [] for layer in layers}
    for row in positions.itertuples():
        ids, acts = record_activations(model, wiki[row.doc], 128, layers)
        positions.loc[row.Index, "nonsemantic"] = int(ids[0, row.position]) in excluded
        for layer in layers:
            vectors[layer].append(acts[layer][row.position].cpu() - means[layer])
    output = []
    for layer in layers:
        v = torch.stack(vectors[layer]).to(model.input_device)
        avg = torch.zeros_like(v)
        for doc, pos in calibration:
            graph = TransportGraph(
                model, model.encode(wiki[doc], max_length=128), layer
            )
            f = graph.derivatives(pos, "rlens")
            avg += torch.cat(
                [
                    compute_batch(f, graph.base[0, pos], chunk, "rlens")
                    for chunk in v.split(8)
                ]
            )
        norms_out = positions.copy()
        norms_out["quad_norm"] = (
            (avg / (2 * len(calibration))).norm(dim=1).cpu().tolist()
        )
        norms_out["layer"] = layer
        output.append(norms_out)
    data = norms.merge(
        pd.concat(output), on=["doc", "position", "layer"], validate="one_to_one"
    )
    rows = []
    for layer, b in data.groupby("layer"):
        for group, select in [
            ("all", b),
            ("semantic", b[~b.nonsemantic.astype(bool)]),
            ("excluded", b[b.nonsemantic.astype(bool)]),
        ]:
            if select.empty:
                continue
            median = select.norm_delta.median()
            n_top = max(1, int(np.ceil(0.05 * len(select))))
            top = select.nlargest(n_top, "norm_delta")
            rows.append(
                dict(
                    layer=layer,
                    token_class=group,
                    n=len(select),
                    ratio_median=select.ratio.median(),
                    ratio_p25=select.ratio.quantile(0.25),
                    ratio_p75=select.ratio.quantile(0.75),
                    fraction_over_3x_median=(select.norm_delta > 3 * median).mean(),
                    n_top=n_top,
                    term_norm_share_top5=top.quad_norm.sum() / select.quad_norm.sum(),
                )
            )
    data.to_csv(dest / "pilot-concentration.csv.gz", index=False)
    pd.DataFrame(rows).to_csv(dest / "concentration-summary.csv", index=False)
    info = json.loads((dest / "result.json").read_text())
    info.update(
        norm_share="sum of norms from largest 5% of displacements divided by sum of all quadratic norms",
        calibration=calibration,
        semantics="AD-frozen",
        token_class="released non-semantic vocabulary exclusion, with candidate sparing",
    )
    (dest / "result.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
