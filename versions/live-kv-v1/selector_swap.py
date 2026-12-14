"""Compare top-10 layer votes with maximum source logits on Qwen swap prompts."""

import json
from collections import Counter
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
)
from reader import Capture, sample, sites, sources, vectors
from lens_evals.eval_utils import candidate_token_ids
from jpp_eval import native_logits, target_ranks

FOLDER = "selector-swap-v1"


def choose(layers, ranks, logits, start):
    """Ties use fixed proposal order. Neither selection sees the replacement or answer."""
    ids = range(start, len(ranks))
    vote = Counter()
    for j in ids:
        if ranks[j] <= 10:
            # One vote per distinct layer per successful list.
            vote.update(dict.fromkeys(layers[j]).keys())
    assert len(vote) >= 7
    best = sorted(ids, key=lambda j: -logits[j])[:7]
    return dict(
        frequent=sorted(k for k, _ in vote.most_common(7)),
        high_logit=sorted({l for j in best for l in layers[j]}),
        vote_counts=vote.most_common(),
        top_lists=[j + 1 for j in best],
        n_hits=sum(ranks[j] <= 10 for j in ids),
    )


def propose(run, trial, i, old):
    ids = run.model.encode(trial.prompt, max_length=512)
    length = ids.size(1)
    coords = sample(run.n, run.blocks, length, i)
    current, blocks = sites(run.anchors, coords)
    with Capture(run.model, range(run.n), blocks, whole=True).hooks() as cap:
        run.forward(ids)
    vals, rows = sources(cap, current, coords, length, run.device)
    z = vectors(vals, rows, coords, run.anchors, run.maps)
    src = list(candidate_token_ids(run.model.tokenizer, trial.source))
    assert len(z) == 1000 and src
    rr = []
    ss = []
    for chunk in z.split(192):
        scores = native_logits(run.model, chunk, run.mask)
        rr.append(target_ranks(scores, src))
        ss.append(scores[:, src].amax(1))
    assert torch.isfinite(torch.cat(ss)).all()
    ranks = torch.cat(rr).tolist()
    logits = torch.cat(ss).tolist()
    layers = [[l] for l in run.anchors] + coords[:, :2].tolist()
    expected = old["selected"]["jpp"]
    assert len(expected["clean_ranks"]) == 1000
    assert coords[expected["list"] - 8].tolist() == expected["layers"] + [
        expected["lag"]
    ]
    changes = sum(x != y for x, y in zip(ranks, expected["clean_ranks"]))
    hits_changed = sum(
        (x <= 10) != (y <= 10) for x, y in zip(ranks, expected["clean_ranks"])
    )
    # Use the actual archived readout ranks for the vote. Verify the replay independently.
    assert hits_changed < 30, (i, hits_changed)
    plans = {
        k: choose(layers, expected["clean_ranks"], logits, st)
        for k, st in [("all", 0), ("pairs", 7)]
    }
    return dict(
        length=length,
        forms=src,
        coords=coords.tolist(),
        raw_logits=logits,
        ranks=ranks,
        changed_ranks=changes,
        changed_hits=hits_changed,
        plans=plans,
    )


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
    fmt = probe_swap_formatting_token_ids(run.model)
    args = dict(
        model=run.model,
        lenses={"jpp": lens},
        scales=PROBE_SWAP_SCALES,
        formatting_token_ids=fmt,
        max_seq_len=512,
    )
    trials = load_probe_swap_trials(include_controls=False)
    assert len(trials) == 90
    included = 0
    for i, trial in enumerate(trials):
        path = out / f"{i:03d}.json"
        prev = json.loads((run.out / "stock" / path.name).read_text())
        old = json.loads((run.out / "swap" / path.name).read_text())
        assert prev["item"] == old["name"] == trial.name
        base = [r for r in prev["rows"] if r["lens"] == "jpp-vanilla-start1"]
        # Eligibility comes from the archived clean forward, identical for every arm.
        if not base or base[0]["clean_baseline_word_rank"] != 1:
            continue
        included += 1
        if path.exists():
            continue
        proposal = propose(run, trial, i, old)
        groups = {}
        for pool, p in proposal["plans"].items():
            for name in ("frequent", "high_logit"):
                groups.setdefault(tuple(p[name]), []).append(pool + "_" + name)
        clean = {}
        union = sorted({l for band in groups for l in band})
        master = SwapEvalRunner(band_layers=union, **args)
        cache = master._clean_pass(trial.prompt, clean)
        assert torch.isfinite(cache.logits_V).all()
        results = []
        for band, names in groups.items():
            runner = SwapEvalRunner(band_layers=list(band), **args)
            for scale in PROBE_SWAP_SCALES:
                r = runner.run_trial(trial, "jpp", scale=scale, clean_cache=clean)
                assert r is not None and r.n_swap_positions == proposal["length"] - 1
                assert set(r.swapped_layers) == set(band) and not r.skipped_layers
                assert r.clean_baseline_word_rank == 1
                assert r.clean_success_word_rank == base[0]["clean_success_word_rank"]
                results.append(
                    dict(
                        names=names,
                        scale=scale,
                        rank=r.success_word_rank,
                        prior=r.clean_success_word_rank,
                        before=r.clean_baseline_word_rank,
                        positions=r.n_swap_positions,
                        layers=list(r.swapped_layers),
                        next_token=r.next_token,
                        logprob=r.success_logprob,
                        edit_norm_ratio=r.edit_norm_ratio,
                    )
                )
        save(
            path,
            dict(
                item=trial.name, index=i, source=trial.source, rows=results, **proposal
            ),
        )
        print(
            "COMPLETE",
            included,
            trial.name,
            "changed",
            proposal["changed_ranks"],
            proposal["changed_hits"],
            "layers",
            proposal["plans"]["all"]["frequent"],
            proposal["plans"]["all"]["high_logit"],
            flush=True,
        )
    assert included == 67 and len(list(out.glob("*.json"))) == 67
    print("VERIFIED", included, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    run = Run("qwen")
    with staged_dispatch(), patch.object(torch.Tensor, "to", staged_to):
        evaluate(run)
