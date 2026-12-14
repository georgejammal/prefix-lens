"""Compare fixed readouts on nested 16-, 64- and 256-position curvature estimates."""

import argparse
import fcntl
import json
import time
from pathlib import Path

import pandas as pd
import torch

import jpp_cli as cli
from h_bootstrap import summarize
from h_prepare import metadata
from h_score import CachedCorrection, clipped
from hlens.cache import readout_cache
from hlens.readouts import CenteredReadout
from lens_evals.readout_evals.readout_evals import ReadoutEvalRunner
from workspace_lens import get_hf_model
from workspace_lens.utils import get_position_mask_with_early_skips, load_lens_file


def load_means(out, split, cache, positions):
    bank = torch.load(out / f"full-{split}-rlens-n16.pt", weights_only=True)
    assert list(map(tuple, bank["item_keys"])) == cache.item_keys
    assert list(map(tuple, bank["points"])) == positions[:16]
    totals = {l: torch.zeros_like(v) for l, v in bank["values"].items()}
    source = out / f"contributions-{split}-rlens"
    averages = {}
    for i, expected in enumerate(positions):
        point = torch.load(source / f"point-{i:03}.pt", weights_only=True)
        assert (
            list(map(tuple, point["keys"])) == cache.item_keys
            and tuple(point["point"]) == expected
        )
        for layer, value in point["values"].items():
            if not torch.isfinite(value).all():
                raise ValueError(f"nonfinite contraction at {split}, {i}, {layer}")
            totals[layer] += value
        if i == 15:
            assert all(
                torch.equal(totals[l] / 16, v) for l, v in bank["values"].items()
            )
        if i + 1 in {16, 64, len(positions)}:
            averages[i + 1] = {l: v * (0.5 / (i + 1)) for l, v in totals.items()}
    return averages


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--calibration", type=int, choices=[64, 256], default=64)
    args = parser.parse_args()
    nmax = args.calibration
    start = time.monotonic()
    root = Path("..").resolve()
    tag = args.model.split("/")[-1]
    out = root / "artifacts" / tag
    dest = root / "results/E2" / tag / f"calibration-{nmax}"
    dest.mkdir(exist_ok=True, parents=True)
    guard = (dest / "readout.lock").open("a")
    fcntl.flock(guard, fcntl.LOCK_EX)
    if (dest / "result.json").exists():
        return
    model = get_hf_model(args.model, attn_implementation="sdpa")
    model._hf_model.eval().requires_grad_(False)
    means = torch.load(out / "means.pt", weights_only=True)
    thresholds = torch.load(out / "thresholds.pt", weights_only=True)
    layers = sorted(means)
    selected = json.loads(
        (root / "results/selection" / tag / "nonzero-locked.json").read_text()
    )
    assert (
        selected["anchor"] == "Jpp"
        and selected["scale"] == "raw"
        and selected["coefficient"] == 0.25
    )
    jpp = load_lens_file(str(out / "Jpp.pt"), hf_model_name=args.model)
    anchors = {"Jpp": jpp, "Jpp_centered": CenteredReadout(jpp, means)}
    if not tag.endswith("-Base"):
        anchors["Jpp_K32"] = load_lens_file(
            str(root / "artifacts/K32-study/artifacts" / tag / "Jpp.pt"),
            hf_model_name=args.model,
        )
    docs = json.loads((root / "artifacts/prompts.json").read_text())[:64]
    tokens = [model.encode(d, max_length=128) for d in docs]
    all_positions = [
        (d, s)
        for d, t in enumerate(tokens)
        for s in torch.where(get_position_mask_with_early_skips(t.shape[1], 16))[
            0
        ].tolist()
    ]
    order = torch.randperm(
        len(all_positions), generator=torch.Generator().manual_seed(0)
    ).tolist()
    positions = [all_positions[i] for i in order[:nmax]]
    assert len(set(positions)) == nmax
    agreement = []
    identity = {}
    for split in ["fit", "held-out"]:
        _, items, excluded = cli.load_items_and_exclusions(
            model,
            eval_data_dir="data/jlens/evaluations",
            correctness_csv=str(root / "results/R1" / tag / "correctness.csv"),
            hf_model_name=args.model,
            layers=layers,
            readout_max_seq_len=512,
            items_spec=split + ":0",
        )
        cache = readout_cache(
            cli.readout_runner(model, layers=layers, max_seq_len=512),
            items,
            out / (split + "-residuals.pt"),
            args.model,
        )
        identity[split] = set(cache.item_keys)
        if split == "held-out":
            assert not identity["fit"].intersection(identity["held-out"])
        norms = {
            l: (cache.residuals_L_dict_PN[l] - means[l]).norm(dim=1) for l in layers
        }
        methods = dict(anchors)
        for n, raw in load_means(out, split, cache, positions).items():

            def add(name, anchor, coefficient, clip, shuffle=False):
                values = clipped(raw, norms, thresholds, clip, shuffle)
                methods[f"{name}_N{n}"] = CachedCorrection(
                    anchors[anchor], cache.residuals_L_dict_PN, values, coefficient
                )

            add("H_nonzero", "Jpp", selected["coefficient"], selected["clip"])
            add(
                "H_nonzero_shuffled",
                "Jpp",
                selected["coefficient"],
                selected["clip"],
                True,
            )
            add("H_original", "Jpp_centered", 1.0, "none")
            add("H_original_shuffled", "Jpp_centered", 1.0, "none", True)
            if "Jpp_K32" in anchors:
                add("H_K32_fixed", "Jpp_K32", 0.25, "none")
                add("H_K32_shuffled", "Jpp_K32", 0.25, "none", True)
        ranks = ReadoutEvalRunner(
            model, methods, layers=layers, max_seq_len=512, excluded_token_ids=excluded
        ).run(items)
        ranks.to_csv(dest / (split + "-ranks.csv.gz"), index=False)
        earlier = pd.read_csv(
            dest.parent / (split + "-ranks.csv.gz"), keep_default_na=False
        )
        compare = [
            ("Jpp", "Jpp"),
            ("Jpp_centered", "Jpp_centered"),
            ("H_nonzero_N16", "H_fit_nonzero"),
            ("H_original_N16", "H_original"),
        ]
        if split == "held-out" and "Jpp_K32" in anchors:
            previous_wide = pd.read_csv(
                root / "results/signed-curvature" / tag / "held-out-ranks.csv.gz",
                keep_default_na=False,
            )
            earlier = pd.concat(
                [
                    earlier,
                    previous_wide[previous_wide.lens.isin(["H_K32_fixed", "Jpp_K32"])],
                ],
                ignore_index=True,
            )
            compare.extend([("H_K32_fixed_N16", "H_K32_fixed"), ("Jpp_K32", "Jpp_K32")])
        if nmax == 256:
            lower = pd.read_csv(
                dest.parent / "calibration-64" / (split + "-ranks.csv.gz"),
                keep_default_na=False,
            )
            names = [n for n in lower.lens.unique() if n.endswith("_N64")]
            earlier = pd.concat(
                [earlier, lower[lower.lens.isin(names)]], ignore_index=True
            )
            compare.extend((name, name) for name in names)
        keys = ["eval", "item", "intermediate", "layer"]
        for name, old_name in compare:
            a = ranks[ranks.lens == name].set_index(keys)["rank"].sort_index()
            b = earlier[earlier.lens == old_name].set_index(keys)["rank"].sort_index()
            if not a.index.equals(b.index):
                raise ValueError("rank identity differs")
            agreement.append(
                dict(
                    split=split,
                    lens=name,
                    observations=len(a),
                    exact=float((a == b).mean()),
                    top10=float(((a <= 10) == (b <= 10)).mean()),
                )
            )
        pd.DataFrame(agreement).to_csv(dest / "reference-agreement.csv", index=False)
        if min(a["exact"] for a in agreement) != 1:
            raise ValueError("fixed 16-position ranks differ from the reference")
        refs = [
            "Jpp",
            "Jpp_centered",
            "H_nonzero_N16",
            "H_original_N16",
            f"H_nonzero_shuffled_N{nmax}",
            f"H_original_shuffled_N{nmax}",
        ]
        if "Jpp_K32" in anchors:
            refs += ["Jpp_K32", "H_K32_fixed_N16", f"H_K32_shuffled_N{nmax}"]
        if nmax == 256:
            refs += ["H_nonzero_N64", "H_original_N64", "H_K32_fixed_N64"]
        summarize(ranks, references=refs).to_csv(
            dest / ("summary.csv" if split == "held-out" else "fit-summary.csv"),
            index=False,
        )
        if split == "held-out":
            shared = ["Jpp", f"H_nonzero_N{nmax}"] + (
                ["Jpp_K32", f"H_K32_fixed_N{nmax}"] if "Jpp_K32" in anchors else []
            )
            chosen_ranks = ranks[ranks.lens.isin(shared)]
            reference_names = [k for k in anchors if k in shared]
            summarize(
                chosen_ranks, references=reference_names, confidence=1 - 0.05 / 5
            ).to_csv(dest / "joint-calibration-adjusted.csv", index=False)
            if nmax == 64:
                summarize(
                    chosen_ranks, references=reference_names, confidence=1 - 0.05 / 3
                ).to_csv(dest / "calibration-adjusted.csv", index=False)
    details = dict(
        positions=positions,
        split_sizes={k: len(v) for k, v in identity.items()},
        locked_nonzero=selected,
        confidence_family="Three ordinary-anchor N64 contrasts at 98.33% and five across N64 and N256 at 99%. Separate exploratory families.",
    )
    (dest / "result.json").write_text(
        json.dumps(
            dict(**metadata(args.model, model, start, args), **details), indent=2
        )
    )


if __name__ == "__main__":
    main()
