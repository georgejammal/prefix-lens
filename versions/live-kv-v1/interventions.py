"""Published swap coordinates, plus explicit changes in selected layers and positions."""

from collections import Counter
from contextlib import ExitStack
from functools import partial
from pathlib import Path
import torch
from torch.nn.functional import normalize
from lens_evals.causal_evals.probe_swap import (
    PROBE_SWAP_SCALES,
    load_probe_swap_trials,
    probe_swap_formatting_token_ids,
)
from lens_evals.eval_utils import (
    candidate_token_ids,
    resolve_swap_token,
    single_token_ids,
)
from workspace_lens.interventions.interventions import NEAR_PARALLEL_ABS_COSINE
from reader import Capture, sample, sites, sources, vectors
from jpp_eval import native_logits, target_ranks
from hlens.device import gpu_transfer

ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT.parent / "third_party/jpp_lens/data/experiment-snapshots"
ARMS = ("jpp", "logit")


def directions(run, arm, layer, ids):
    atom = run.model._lm_head.weight[ids].float()
    if arm == "jpp":
        atom = atom @ run.maps[layer]
    return normalize(atom, dim=1).T.contiguous()


def clamp_hook(edits, module, args, output):
    x = output.clone()
    for batch, start, A, P, goal, weight in edits:
        old = output[batch, start:].float()
        correction = (goal - old @ P.T) @ A.T
        x[batch, start:] = (old + weight * correction).to(output.dtype)
    return x


def swap(run, i, group):
    tok = run.model.tokenizer
    item = group[0]
    ids = run.model.encode(item.prompt, max_length=512)
    length = ids.size(1)
    coords = sample(run.n, run.blocks, length, i)
    current, layers = sites(run.anchors, coords)
    with Capture(run.model, range(run.n), layers, whole=True).hooks() as cap:
        clean = run.forward(ids).logits[0, -1].float()
    vals, rows = sources(cap, current, coords, length, run.device)
    src = candidate_token_ids(tok, item.source)
    result = dict(name=item.name, index=i, selected={}, skipped=[], rows=[])
    if not src:
        result["skipped"].append("unresolvable intermediate")
        return result
    # Candidate generation is blind. Selection for intervention uses only the known source.
    # Freeze the highest-ranking mixture (first list breaks ties) across scales and controls.
    for arm in ARMS:
        z = vectors(vals, rows, coords, run.anchors, run.maps if arm == "jpp" else None)
        ranks = torch.cat(
            [
                target_ranks(native_logits(run.model, x, run.mask), src)
                for x in z.split(192)
            ]
        )
        j = int(ranks[7:].argmin())
        selected = coords[j].tolist()
        result["selected"][arm] = dict(
            layers=selected[:2],
            lag=selected[2],
            rank=int(ranks[7 + j]),
            list=j + 8,
            clean_ranks=ranks.tolist(),
        )
    mask = run.format_mask

    def rank(s, forms):
        word = s.index_fill(0, gpu_transfer(mask, s.device), -torch.inf)
        return int((word > word[forms].max()).sum()) + 1

    for trial in group:
        source = resolve_swap_token(tok, trial.source)[0]
        target = resolve_swap_token(tok, trial.target)[0]
        baseline = single_token_ids(tok, trial.baseline_surfaces)
        success = single_token_ids(tok, trial.success_surfaces)
        if source is None or target is None or not baseline or not success:
            result["skipped"].append(trial.variant)
            continue
        before = rank(clean, baseline)
        prior = rank(clean, success)
        for arm in ARMS:
            selected = Counter(result["selected"][arm]["layers"])
            bases = {}
            skipped = []
            for layer in set(run.anchors) | set(selected):
                A = directions(run, arm, layer, [source, target])
                if abs(float(A[:, 0] @ A[:, 1])) >= NEAR_PARALLEL_ABS_COSINE:
                    skipped.append(layer)
                    continue
                device = cap.states[layer].device
                A = gpu_transfer(A, device)
                P = torch.linalg.pinv(A)
                swapped = (cap.states[layer].float() @ P.T).flip(-1)
                bases[layer] = (A, P, swapped)
            # Include the attention sink only in the explicit all-token experiments.
            for method, ls in (
                ("vanilla", run.anchors),
                ("selected", list(selected)),
                ("weighted", list(selected)),
            ):
                used = [l for l in ls if l in bases]
                if not used:
                    result["skipped"].append(
                        [trial.variant, arm, method, "near-parallel"]
                    )
                    continue
                plans = [
                    (start, scale) for start in (1, 0) for scale in PROBE_SWAP_SCALES
                ]
                with ExitStack() as stack:
                    for layer in used:
                        A, P, targets = bases[layer]
                        weight = selected[layer] / 2 if method == "weighted" else 1.0
                        edits = [
                            (b, start, A, P, scale * targets[start:], weight)
                            for b, (start, scale) in enumerate(plans)
                        ]
                        hook = run.model.layers[layer].register_forward_hook(
                            partial(clamp_hook, edits)
                        )
                        stack.callback(hook.remove)
                    logits = (
                        run.model._hf_model(
                            input_ids=ids.repeat(len(plans), 1),
                            use_cache=False,
                            logits_to_keep=1,
                        )
                        .logits[:, -1]
                        .float()
                    )
                assert torch.isfinite(logits).all()
                for s, (start, scale) in zip(logits, plans):
                    result["rows"].append(
                        dict(
                            variant=trial.variant,
                            arm=arm,
                            method=method,
                            first=start,
                            scale=scale,
                            before=before,
                            prior=prior,
                            rank=rank(s, success),
                            layers=used,
                            skip=sorted(set(ls) & set(skipped)),
                            positions=length - start,
                        )
                    )
    return result


def run_task(run, task):
    from experiment import save

    if task == "swap":
        trials = load_probe_swap_trials(
            str(
                Path(__file__).resolve().parents[2]
                / "third_party/jpp_lens/data/jlens/experiments/probe-swap.json"
            )
        )
        run.format_mask = torch.tensor(
            probe_swap_formatting_token_ids(run.model),
            device=run.device,
            dtype=torch.long,
        )
        cases = [trials[i : i + 3] for i in range(0, len(trials), 3)]
        assert len(cases) == 90 and all(len({t.prompt for t in g}) == 1 for g in cases)
        do = swap
    elif task == "suppression":
        from suppression import cases, measure

        do = measure
    else:
        raise ValueError(task)
    for i, case in enumerate(cases):
        path = run.out / task / f"{i:03d}.json"
        if path.is_file():
            continue
        data = do(run, i, case)
        save(path, data)
        if i % 10 == 0:
            print(task, i + 1, len(cases), flush=True)
    print(task, "COMPLETE", len(cases), flush=True)
