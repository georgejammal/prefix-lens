"""Paired multihop answer/bridge audit and top-token case studies on locked outputs."""

import json
import numpy as np
import pandas as pd
import torch
from lens_evals.eval_utils import candidate_token_ids
from lens_evals.readout_evals.readout_evals import min_rank_over_candidates
from workspace_lens.utils import token_id_mask_Bool_V, vocab_size_of


@torch.no_grad()
def readout_audits(
    model,
    selected,
    residuals,
    anchors,
    anchor_name,
    terms,
    coefficient,
    means,
    excluded,
    raw,
    dest,
    variant=None,
):
    anchor = anchors[anchor_name]
    for lens in anchors.values():
        lens.move_parameters_to_device(model.input_device)
    mask = token_id_mask_Bool_V(excluded, vocab_size_of(model)).to(model.input_device)
    rows = []
    case_rows = []
    per_pair = (
        raw[raw.lens.isin(["H", "Jpp", "Jpp_centered"])]
        .groupby(["eval", "item", "intermediate", "lens"])["rank"]
        .min()
        .unstack("lens")
    )
    for i, item in enumerate(selected):
        task, key = item.eval_slug, item.name
        if (task, key) not in per_pair.index.droplevel("intermediate"):
            continue
        pairs = per_pair.loc[(task, key)]
        changed = pairs[
            ((pairs.H <= 10) != (pairs.Jpp <= 10))
            | ((pairs.H <= 10) != (pairs.Jpp_centered <= 10))
        ]
        if changed.empty and task != "multihop":
            continue
        ids_answer = (
            candidate_token_ids(model.tokenizer, item.target)
            if task == "multihop" and item.target
            else []
        )
        ids_answer = [x for x in ids_answer if x not in excluded]
        for l in residuals.layers:
            h = residuals.residuals_L_dict_PN[l][i : i + 1].to(model.input_device)
            linear = anchor.transport(h, l)
            quad = coefficient * terms[l][i : i + 1].to(h)
            preds = {
                "H": linear + quad,
                **{k: probe.transport(h, l) for k, probe in anchors.items()},
            }
            for method, y in preds.items():
                logits = model.unembed(y).float()[0].masked_fill(mask, -float("inf"))
                if ids_answer:
                    answer = min_rank_over_candidates(logits, ids_answer)
                    bridges = [
                        min_rank_over_candidates(logits, cids)
                        for cids in residuals.candidate_ids_P_list[i].values()
                    ]
                    rows.append(
                        dict(
                            item=key,
                            layer=l,
                            method=method,
                            answer_hit=float(answer <= 10),
                            bridge_hit=np.mean(np.array(bridges) <= 10),
                        )
                    )
                if not changed.empty:
                    token_ids = logits.topk(10).indices.tolist()
                    case_rows.append(
                        dict(
                            task=task,
                            item=key,
                            layer=l,
                            method=method,
                            changed_intermediates=changed.index.tolist(),
                            h_ranks=changed.H.tolist(),
                            jpp_ranks=changed.Jpp.tolist(),
                            centered_ranks=changed.Jpp_centered.tolist(),
                            method_layer_ranks=[
                                min_rank_over_candidates(
                                    logits, residuals.candidate_ids_P_list[i][word]
                                )
                                for word in changed.index
                            ],
                            top10=[model.tokenizer.decode([tid]) for tid in token_ids],
                            correction_over_anchor=float(
                                quad.norm() / linear.norm().clamp_min(1e-12)
                            ),
                            prompt=item.prompt,
                            target=item.target,
                        )
                    )
    d4 = dest.parent.parent / "E4" / dest.name
    d5 = dest.parent.parent / "E5" / dest.name
    if variant:
        d4 = d4 / variant
        d5 = d5 / variant
    d4.mkdir(exist_ok=True, parents=True)
    d5.mkdir(exist_ok=True, parents=True)
    df = pd.DataFrame(rows)
    df.to_csv(d4 / "per-item.csv", index=False)
    summary = []
    rng = np.random.default_rng(0)
    if len(df):
        for layer, block, ref in (
            (l, b, k) for l, b in df.groupby("layer") for k in anchors
        ):
            a = block[block.method == "H"].set_index("item")
            b = block[block.method == ref].set_index("item").loc[a.index]
            d = (a.answer_hit - b.answer_hit) - (a.bridge_hit - b.bridge_hit)
            draws = rng.integers(len(d), size=(10000, len(d)))
            lo, hi = np.quantile(d.to_numpy()[draws].mean(1), [0.025, 0.975])
            summary.append(
                dict(
                    layer=layer,
                    reference=ref,
                    n=len(d),
                    H_answer=a.answer_hit.mean(),
                    anchor_answer=b.answer_hit.mean(),
                    H_bridge=a.bridge_hit.mean(),
                    anchor_bridge=b.bridge_hit.mean(),
                    differential=d.mean(),
                    ci_lo=lo,
                    ci_hi=hi,
                )
            )
    pd.DataFrame(summary).to_csv(d4 / "layer-summary.csv", index=False)
    (d4 / "result.json").write_text(
        json.dumps(
            {
                "n_scoreable_multihop_items": int(df.item.nunique()) if len(df) else 0,
                "comparison": "selected H vs J++ and centred J++; per-layer paired gain in final minus bridge recall@10",
                "layers": summary,
            },
            indent=2,
        )
    )
    with (d5 / "cases.jsonl").open("w") as f:
        for row in case_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    changed_items = {(r["task"], r["item"]) for r in case_rows}
    (d5 / "result.json").write_text(
        json.dumps(
            {
                "n_items_changed_vs_either_reference": len(changed_items),
                "case_logits": "H and both linear references at each layer",
                "rank_fields": "h_ranks, jpp_ranks and centered_ranks are minima over all evaluated blocks; method_layer_ranks and top10 apply to the individual row’s block and method.",
            },
            indent=2,
        )
    )
