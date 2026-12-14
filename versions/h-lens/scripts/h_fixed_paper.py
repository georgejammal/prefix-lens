"""Score fixed nonzero H on the paper's published item split with an independently fitted J++."""

import json
import fcntl
import time
from pathlib import Path
import pandas as pd
import torch
import jpp_cli as cli
from h_bootstrap import summarize
from h_full import compute_batch
from h_prepare import metadata
from h_score import CachedCorrection, clipped
from hlens.cache import readout_cache
from hlens.graph import TransportGraph
from hlens.readouts import CenteredReadout
from hlens.tuned import load_tuned
from lens_evals.readout_evals.readout_evals import ReadoutEvalRunner, ReadoutResiduals
from lens_evals.readout_evals.readout_eval_items import (
    load_readout_eval_items,
    MACRO_EVALS,
    non_semantic_token_ids,
)
from workspace_lens import get_hf_model
from workspace_lens.fitting.condense_experts.expert_jacobians import ExpertJacobians
from workspace_lens.utils import load_lens_file, vocab_size_of


def main():
    name = "Qwen/Qwen3-1.7B"
    tag = name.split("/")[-1]
    root = Path("..").resolve()
    t0 = time.monotonic()
    out = root / "artifacts" / tag
    dest = root / "results/fixed-paper-cohort" / tag
    dest.mkdir(exist_ok=True, parents=True)
    aux = out / "fixed-paper-cohort"
    aux.mkdir(exist_ok=True)
    guard = (aux / "stage.lock").open("a")
    fcntl.flock(guard.fileno(), fcntl.LOCK_EX)
    if (dest / "result.json").exists():
        return
    model = get_hf_model(name, attn_implementation="sdpa")
    model._hf_model.eval().requires_grad_(False)
    layers = [i * model.n_layers // 8 for i in range(1, 8)]
    published = pd.read_csv(root / "artifacts/published-model-split.csv")
    raw = load_readout_eval_items(slugs=MACRO_EVALS)
    runner = cli.readout_runner(model, layers=layers, max_seq_len=512)
    keys = lambda x: (x.eval_slug, x.name)
    scoreable = set(map(keys, runner.scoreable_items(raw)))
    sets = {}
    missing = {}
    for split, n in [("fit", 80), ("held-out", 329)]:
        b = published[published.split == split]
        wanted = set(zip(b["eval"], b.item))
        assert len(wanted) == n
        sets[split] = [i for i in raw if keys(i) in wanted and keys(i) in scoreable]
        missing[split] = sorted(wanted - scoreable)
    fit, held = sets["fit"], sets["held-out"]
    assert not set(map(keys, fit)) & set(map(keys, held))
    included = set(map(keys, fit + held))
    selected = [i for i in raw if keys(i) in included]
    excluded = non_semantic_token_ids(model.tokenizer, vocab_size=vocab_size_of(model))
    if not (aux / "Jpp.pt").exists():
        experts = ExpertJacobians.load(str(out / "rlens_experts.pt"))
        weights, lens = cli.fit_weights(
            model,
            experts,
            selected,
            layers=layers,
            excluded_token_ids=excluded,
            cache_path=str(aux / "all-residuals.pt"),
            checkpoint_name="paper_fit_ids",
            hf_model_name=name,
            fitting_item_names=[i.name for i in fit],
        )
        lens.save(str(aux / "Jpp.pt"), dtype=torch.float32)
        weights.save(str(aux / "weights.json"))
        del lens, weights, experts
    pd.DataFrame(
        [(i.eval_slug, i.name, split) for split, ls in sets.items() for i in ls],
        columns=["eval", "item", "split"],
    ).to_csv(dest / "scored-ids.csv", index=False)
    test = readout_cache(runner, held, aux / "held-residuals.pt", name)
    means = torch.load(out / "means.pt", weights_only=True)
    norms = {l: (test.residuals_L_dict_PN[l] - means[l]).norm(dim=1) for l in layers}
    index = {k: i for i, k in enumerate(test.item_keys)}
    terms = {l: torch.zeros_like(test.residuals_L_dict_PN[l]) for l in layers}
    seen = set()
    expected = None
    for split in ("fit", "held-out"):
        cache = ReadoutResiduals.load(out / f"{split}-residuals.pt")
        bank = torch.load(out / f"full-{split}-rlens-n16.pt", weights_only=True)
        assert (
            bank["model"] == name
            and list(map(tuple, bank["item_keys"])) == cache.item_keys
        )
        if expected is None:
            expected = bank["points"]
        assert bank["points"] == expected
        for j, key in enumerate(cache.item_keys):
            if key not in index:
                continue
            i = index[key]
            if any(
                not torch.equal(
                    test.residuals_L_dict_PN[l][i], cache.residuals_L_dict_PN[l][j]
                )
                for l in layers
            ):
                continue
            assert i not in seen
            seen.add(i)
            for l in layers:
                terms[l][i] = 0.5 * bank["values"][l][j]
    needed = sorted(set(range(len(held))) - seen)
    if needed:
        saved = aux / "new-terms.pt"
        if saved.exists():
            blob = torch.load(saved, weights_only=True)
            assert (
                blob["keys"] == [test.item_keys[i] for i in needed]
                and blob["points"] == expected
            )
            for l in layers:
                terms[l][needed] = blob["terms"][l]
        else:
            core = get_hf_model(name, attn_implementation="eager")
            core._hf_model.float().eval().requires_grad_(False)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            docs = json.loads((root / "artifacts/prompts.json").read_text())
            delta = {
                l: (test.residuals_L_dict_PN[l][needed] - means[l]).to(
                    core.input_device
                )
                for l in layers
            }
            for j, (doc, s) in enumerate(expected):
                ids = core.encode(docs[doc], max_length=128)
                for l in layers:
                    g = TransportGraph(core, ids, l)
                    f = g.derivatives(s, "rlens")
                    new = torch.cat(
                        [
                            compute_batch(f, g.base[0, s], v, "rlens")
                            for v in delta[l].split(8)
                        ]
                    ).cpu()
                    if not torch.isfinite(new).all():
                        raise FloatingPointError("invalid calibration result")
                    terms[l][needed] += 0.5 * new / len(expected)
                print(
                    "fixed-cohort curvature",
                    j + 1,
                    len(needed),
                    "missing item vectors",
                    flush=True,
                )
            torch.save(
                dict(
                    keys=[test.item_keys[i] for i in needed],
                    points=expected,
                    terms={l: terms[l][needed] for l in layers},
                ),
                saved,
            )
            del core
            torch.cuda.empty_cache()
    jpp = load_lens_file(str(aux / "Jpp.pt"), hf_model_name=name)
    centered = CenteredReadout(jpp, means)
    lenses = cli.load_lenses(
        ["logit", str(out / "R.pt")], model, hf_model_name=name, layers=layers
    )
    lenses.update(
        Jpp=jpp,
        Jpp_centered=centered,
        Tuned=load_tuned(out / "tuned.pt", model.input_device),
    )
    shuffle = clipped(terms, norms, {}, "none", True)
    for label, anchor in [("H_original", centered), ("H_anchor", jpp)]:
        lenses[label] = CachedCorrection(anchor, test.residuals_L_dict_PN, terms, 1.0)
        lenses[label + "_shuffled"] = CachedCorrection(
            anchor, test.residuals_L_dict_PN, shuffle, 1.0
        )
    ranks = ReadoutEvalRunner(
        model, lenses, layers=layers, max_seq_len=512, excluded_token_ids=excluded
    ).run(held)
    ranks.to_csv(dest / "held-out-ranks.csv.gz", index=False)
    summarize(
        ranks,
        references=[
            "Jpp",
            "Jpp_centered",
            "Tuned",
            "logit",
            "H_original_shuffled",
            "H_anchor_shuffled",
        ],
    ).to_csv(dest / "summary.csv", index=False)
    (dest / "result.json").write_text(
        json.dumps(
            dict(
                model=name,
                n_fit=len(fit),
                n_held=len(held),
                unscoreable_published_ids=missing,
                n_reused_unlabelled_terms=len(seen),
                n_new_unlabelled_terms=len(needed),
                n_cal=16,
                layers=layers,
                fp32_curvature=True,
                fit_membership="published 27B fit IDs only",
                correctness="released 27B grades applied to this fixed cohort",
                wall_seconds=time.monotonic() - t0,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
