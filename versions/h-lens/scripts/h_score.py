"""Fit-only selection followed by a locked, paired held-out readout evaluation."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import jpp_cli as cli
from hlens.cache import readout_cache
from h_prepare import metadata, pinned_revision
from h_bootstrap import summarize
from hlens.readouts import CenteredReadout
from hlens.audits import readout_audits
from hlens.tuned import load_tuned
from lens_evals.readout_evals.readout_evals import (
    ReadoutEvalRunner,
    min_rank_over_candidates,
)
from lens_evals.readout_evals.readout_eval_scoring import pass_at_k_over_layers
from workspace_lens import get_hf_model
from workspace_lens.utils import masked_lens_logits, token_id_mask_Bool_V, vocab_size_of


def candidate_name(c):
    return f"{c['anchor']}_{c['coefficient']}_{c['clip']}_{c['scale']}"


class CachedCorrection:
    """Adapter for upstream's one shared forward pass per item and ordered layer reads."""

    def __init__(self, anchor, residuals, corrections, coefficient):
        self.anchor = anchor
        self.source_layers = anchor.source_layers
        self.residuals = residuals
        self.corrections = corrections
        self.coefficient = coefficient
        self.cursor = {l: 0 for l in self.source_layers}

    def move_parameters_to_device(self, device):
        self.anchor.move_parameters_to_device(device)

    def transport(self, h, layer):
        index = self.cursor[layer]
        expected = self.residuals[layer][index : index + 1].to(h)
        if h.shape != expected.shape or not torch.equal(expected, h):
            raise ValueError(
                f"cached item residual mismatch at layer {layer}, item {index}"
            )
        self.cursor[layer] += 1
        return self.anchor.transport(h, layer) + self.coefficient * self.corrections[
            layer
        ][index : index + 1].to(h)


def quadratic(payload, residuals, means, kind):
    if kind == "full":
        if list(map(tuple, payload["item_keys"])) != residuals.item_keys:
            raise ValueError("curvature cache and upstream item IDs differ")
        return {l: payload["values"][l] * 0.5 for l in residuals.layers}
    values = {}
    for l in residuals.layers:
        z = (residuals.residuals_L_dict_PN[l] - means[l]) @ payload["bases"][l]
        values[l] = 0.5 * torch.einsum("ia,ib,abn->in", z, z, payload["tensors"][l])
    return values


def clipped(raw, norms, thresholds, clip, shuffle=False):
    output = {}
    for l, term in raw.items():
        length = norms[l]
        if shuffle:
            order = length.argsort(stable=True)
            donor = torch.empty_like(order)
            donor[order] = order.roll(-1)
            term = (
                term[donor]
                * (length / length[donor].clamp_min(1e-12)).square()[:, None]
            )
        if clip == "p90":
            term = (
                term
                * (thresholds[l] / length.clamp_min(1e-12))
                .clamp(max=1)
                .square()[:, None]
            )
        output[l] = term
    return output


@torch.no_grad()
def fit_scores(model, anchors, resid, raw, norms, threshold, excluded):
    # Run each original residual independently, matching the official GEMM shape and tie rule.
    es = token_id_mask_Bool_V(excluded, vocab_size_of(model)).to(model.input_device)
    candidates = [
        dict(anchor=a, coefficient=c, clip=clip, scale=scale)
        for a in anchors
        for c in [0.0, 0.25, 0.5, 1.0, 2.0, -0.5, -1.0]
        for clip in (["none"] if c == 0 else ["p90", "none"])
        for scale in (["raw"] if c == 0 else ["raw", "fit_norm"])
    ]
    rows = []
    scales = {}
    for a, lens in anchors.items():
        scales[a] = {}
        lens.move_parameters_to_device(model.input_device)
        for l in resid.layers:
            fit_linear = lens.transport(
                resid.residuals_L_dict_PN[l].to(model.input_device), l
            )
            scales[a][l] = float(
                fit_linear.norm(dim=-1).median()
                / raw[l].norm(dim=-1).median().clamp_min(1e-12)
            )
            for i, (task, item) in enumerate(resid.item_keys):
                h = resid.residuals_L_dict_PN[l][i : i + 1].to(model.input_device)
                linear = lens.transport(h, l)
                quad = raw[l][i : i + 1].to(linear)
                for c in candidates:
                    if c["anchor"] != a:
                        continue
                    factor = c["coefficient"] * (
                        min(1, threshold[l] / max(float(norms[l][i]), 1e-12)) ** 2
                        if c["clip"] == "p90"
                        else 1
                    )
                    if c["scale"] == "fit_norm":
                        factor *= scales[a][l]
                    logits = (
                        model.unembed(linear + factor * quad)
                        .float()[0]
                        .masked_fill(es, float("-inf"))
                    )
                    for intermediate, ids in resid.candidate_ids_P_list[i].items():
                        rows.append(
                            (
                                task,
                                item,
                                intermediate,
                                l,
                                candidate_name(c),
                                min_rank_over_candidates(logits, ids),
                            )
                        )
    df = pd.DataFrame(
        rows, columns=["eval", "item", "intermediate", "layer", "lens", "rank"]
    )
    numbers = pass_at_k_over_layers(df, [10])
    macro = numbers[numbers["eval"] == "macro"].set_index("lens").pass_at_k
    if not np.isfinite(macro).all():
        raise RuntimeError("incomplete fit macro")
    # Ties favour ordinary J++, lower absolute curvature, the predeclared positive sign, then clipping.
    best = min(
        candidates,
        key=lambda c: (
            -macro[candidate_name(c)],
            c["anchor"] != "Jpp",
            abs(c["coefficient"]),
            c["coefficient"] < 0,
            c["scale"] != "raw",
            c["clip"] != "p90",
        ),
    )
    return best, df, numbers, scales


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["select", "test", "base-fit", "base-test"])
    p.add_argument("model")
    p.add_argument("--kind", choices=["full", "projected"], default="full")
    p.add_argument("--n", type=int, default=16)
    p.add_argument("--rank", type=int, default=4)
    p.add_argument("--root", default="..")
    p.add_argument("--lens", nargs="*", default=["Jpp", "R", "Tuned"])
    args = p.parse_args()
    start = time.monotonic()
    root = Path(args.root).resolve()
    tag = args.model.split("/")[-1]
    out = root / "artifacts" / tag
    lock_path = root / "results" / "selection" / tag / "locked.json"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    split = "fit" if args.stage in ("select", "base-fit") else "held-out"
    dest = (
        root
        / "results"
        / {"select": "selection", "test": "E1", "base-fit": "R2", "base-test": "R5"}[
            args.stage
        ]
        / tag
    )
    dest.mkdir(parents=True, exist_ok=True)
    if args.stage == "test":
        lock = json.loads(lock_path.read_bytes())
        if lock["model"] != args.model:
            raise ValueError("wrong model lock")
        args.kind, args.n, args.rank = lock["kind"], lock["n"], lock["rank"]
    if args.stage == "base-test" and tag == "Qwen3-1.7B" and not lock_path.exists():
        raise ValueError("primary test metrics require prior selection lock")
    model = get_hf_model(args.model, attn_implementation="sdpa")
    model._hf_model.eval().requires_grad_(False)
    layers = [i * model.n_layers // 8 for i in range(1, 8)]
    _, selected, excluded = cli.load_items_and_exclusions(
        model,
        eval_data_dir="data/jlens/evaluations",
        correctness_csv=str(root / "results/R1" / tag / "correctness.csv"),
        hf_model_name=args.model,
        layers=layers,
        readout_max_seq_len=512,
        items_spec=split + ":0",
    )
    lenses = cli.load_lenses(
        ["logit", *[str(out / (l + ".pt")) for l in args.lens if l != "Tuned"]],
        model,
        hf_model_name=args.model,
        layers=layers,
    )
    if "Tuned" in args.lens:
        lenses["Tuned"] = load_tuned(out / "tuned.pt", model.input_device)
    if args.stage in ("select", "test"):
        means = torch.load(out / "means.pt", weights_only=True)
        lens = lenses["Jpp"]
        lenses["Jpp_centered"] = CenteredReadout(lens, means)
        resid = readout_cache(
            cli.readout_runner(model, layers=layers, max_seq_len=512),
            selected,
            out / (split + "-residuals.pt"),
            args.model,
        )
        path = (
            out / f"full-{split}-rlens-n{args.n}.pt"
            if args.kind == "full"
            else out / f"curvature-rlens-r{args.rank}-n{args.n}.pt"
        )
        payload = torch.load(path, weights_only=True)
        if payload["model"] != args.model:
            raise ValueError("incompatible calibration checkpoint")
        raw = quadratic(payload, resid, means, args.kind)
        threshold_path = out / "thresholds.pt"
        threshold = (
            torch.load(threshold_path, weights_only=True)
            if threshold_path.exists()
            else payload["thresholds"]
        )
        norms = {
            l: (resid.residuals_L_dict_PN[l] - means[l]).norm(dim=-1) for l in layers
        }
        if args.stage == "select":
            if lock_path.exists():
                raise FileExistsError("primary candidate was already frozen")
            best, df, table, scales = fit_scores(
                model,
                {l: lenses[l] for l in ("Jpp", "Jpp_centered")},
                resid,
                raw,
                norms,
                threshold,
                excluded,
            )
            df.to_csv(dest / "fit-ranks.csv.gz", index=False)
            table.to_csv(dest / "fit-scores.csv", index=False)
            lock = dict(
                **best,
                kind=args.kind,
                n=args.n,
                rank=args.rank,
                model=args.model,
                revision=pinned_revision(args.model, model),
                layer_scales=scales[best["anchor"]],
                fit_keys=resid.item_keys,
                calibration_points=payload["points"],
                semantics="AD-frozen",
                fit_score_sha256=hashlib.sha256(
                    (dest / "fit-scores.csv").read_bytes()
                ).hexdigest(),
            )
            with lock_path.open("x") as file:
                json.dump(lock, file, indent=2)
            (dest / "result.json").write_text(
                json.dumps(metadata(args.model, model, start, args), indent=2)
            )
            return
        if set(map(tuple, lock["fit_keys"])) & set(resid.item_keys) or lock[
            "calibration_points"
        ] != [list(x) for x in payload["points"]]:
            raise ValueError("fit/test item overlap or changed calibration")
        for label, shuffle in [("H", False), ("H_shuffled", True)]:
            terms = clipped(raw, norms, threshold, lock["clip"], shuffle=shuffle)
            if lock["scale"] == "fit_norm":
                terms = {l: t * lock["layer_scales"][str(l)] for l, t in terms.items()}
            lenses[label] = CachedCorrection(
                lenses[lock["anchor"]],
                resid.residuals_L_dict_PN,
                terms,
                lock["coefficient"],
            )
    runner = ReadoutEvalRunner(
        model, lenses, layers=layers, max_seq_len=512, excluded_token_ids=excluded
    )
    df = runner.run(selected)
    df.to_csv(dest / (split + "-ranks.csv.gz"), index=False)
    if args.stage == "test":
        readout_audits(
            model,
            selected,
            resid,
            {k: lenses[k] for k in ("Jpp", "Jpp_centered")},
            lock["anchor"],
            lenses["H"].corrections,
            lock["coefficient"],
            means,
            excluded,
            df,
            dest,
        )
    refs = [
        name
        for name in ["Jpp", "Jpp_centered", "R", "J", "logit", "Tuned", "H_shuffled"]
        if name in lenses
    ]
    table = summarize(df, references=refs)
    table.to_csv(dest / "summary.csv", index=False)
    pd.DataFrame(
        runner.dropped_intermediates, columns=["eval", "item", "intermediate"]
    ).to_csv(dest / "dropped.csv", index=False)
    (dest / "result.json").write_text(
        json.dumps(
            {
                **metadata(args.model, model, start, args),
                "layers": layers,
                "split": split,
                "n_items": len(selected),
                "excluded_ids": len(excluded),
                "scores": table.query(
                    'eval=="macro" and k==10 and weighting=="item" and reference==""'
                ).to_dict("records"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
