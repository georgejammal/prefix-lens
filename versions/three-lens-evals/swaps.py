"""Site discovery on a clean pass, followed by independent causal interventions."""

from collections import Counter, defaultdict
from contextlib import ExitStack
import json
import math
import random

import torch
from jlens.hooks import ActivationRecorder
from lens_evals.eval_utils import (
    candidate_token_ids,
    resolve_swap_token,
    single_token_ids,
    surface_forms,
)
from workspace_lens.interventions.interventions import NEAR_PARALLEL_ABS_COSINE
from core import HERE, read_queries
from lens_evals.causal_evals.probe_swap import PROBE_SWAP_SCALES

SWEEP_STRENGTHS = PROBE_SWAP_SCALES

# Keep the release inputs separate from our intervention code.
INPUTS = HERE.parents[1] / "third_party/jpp_lens/data/jlens/experiments"
TRIALS = json.loads((INPUTS / "probe-swap.json").read_text())["items"]

# Run the older search-based interventions, arithmetic and suppression controls. These
# predate the pair-only KV reader.


def metrics(logits, original, replacement, format_mask):
    word = logits.clone()
    word[format_mask] = -torch.inf

    def rank(ids):
        return 1 + int((word > word[ids].max()).sum())

    odds = float(logits[replacement].logsumexp(0) - logits[original].logsumexp(0))
    return dict(
        source_rank=rank(original), target_rank=rank(replacement), log_odds=odds
    )


def atoms(reader, source, dest):
    result = {}
    for l, W in reader.maps.items():
        a = torch.nn.functional.normalize(reader.head[[source, dest]] @ W, dim=1)
        if abs(float(a[0] @ a[1])) >= NEAR_PARALLEL_ABS_COSINE:
            continue
        A = a.T.contiguous()
        result[l] = (A, torch.linalg.pinv(A))
    return result


def get_sites(i, stages, layers, last):
    best = [tuple(site) for site in stages["1"]["sites"]]
    size = min(
        range(2, max(int(k) for k in stages if k.isdigit()) + 1),
        key=lambda k: (stages[str(k)]["rank"], k),
    )
    joint = [tuple(site) for site in stages[str(size)]["sites"]]
    plans = {
        "joint": joint,
        "best_single": best,
        "same_layers_current": sorted({(last, l) for p, l in joint}),
        "earlier_only": [s for s in joint if s[0] < last],
    }
    for j, site in enumerate(joint):
        plans[f"member_{j}"] = [site]
    for seed in range(3):
        rng = random.Random(i * 997 + seed)
        ps = []
        for p, l in joint:
            if p == last:
                ps.append((p, l))
                continue
            # Randomize the position within the original lag band (1-4 or >=5).
            possible = [
                q
                for q in range(1, last)
                if ((last - q <= 4) == (last - p <= 4)) and (q, l) not in ps
            ]
            choices = [q for q in possible if (q, l) not in joint]
            ps.append(
                (rng.choice(choices or [q for q in possible if q == p] or possible), l)
            )
        plans[f"position_shuffle_{seed}"] = ps
    return plans


def grouped(sites):
    groups = defaultdict(list)
    for p, l in sorted(set(sites)):
        groups[l].append(p)
    return groups


def intervene(reader, seq, h, plans, atom_sets, original, replacement, clean):
    """One condition per batch row. Bound edit energy in the matched arms."""
    results = []
    for start in range(0, len(plans), 6):
        sub = plans[start : start + 6]
        ops = defaultdict(list)
        realized = [[] for _ in sub]
        for b, plan in enumerate(sub):
            available = atom_sets[plan["direction"]]
            used = [s for s in plan["sites"] if s[1] in available]
            plan["skipped_sites"] = [s for s in plan["sites"] if s[1] not in available]
            for layer, ps in grouped(used).items():
                A, P = available[layer]
                coords = h[layer, 0, ps].float() @ P.T
                desired = plan["strength"] * coords.flip(-1)
                layer_weight = plan.get("layer_weights", {}).get(layer, 1.0)
                norm_per_site = (
                    None
                    if plan["energy"] is None
                    else plan["energy"] / math.sqrt(len(used))
                )
                ops[layer].append((b, ps, A, P, desired, norm_per_site, layer_weight))
        with ExitStack() as stack:
            for layer, edits in ops.items():

                def patch(module, inputs, output, bundle=edits):
                    old = output if torch.is_tensor(output) else output[0]
                    new = old.clone()
                    for b, ps, A, P, desired, norm, layer_weight in bundle:
                        x = old[b, ps].float()
                        delta = (desired - x @ P.T) @ A.T
                        if norm is not None:
                            delta = torch.nn.functional.normalize(delta, dim=-1) * norm
                        y = (x + layer_weight * delta).to(old.dtype)
                        new[b, ps] = y
                        realized[b].append((y.float() - x).square().sum())
                    return new if torch.is_tensor(output) else (new, *output[1:])

                stack.callback(
                    reader.model.layers[layer].register_forward_hook(patch).remove
                )
            rec = stack.enter_context(
                ActivationRecorder(reader.model.layers, at=[reader.model.n_layers - 1])
            )
            reader.model.forward(
                torch.tensor([seq] * (len(sub) + 1), device=reader.model.input_device)
            )
            logits = (
                reader.model.unembed(rec.activations[reader.model.n_layers - 1][:, -1])
                .float()
                .cpu()
            )
        sham = metrics(logits[-1], original, replacement, reader.format_ids)
        for b, plan in enumerate(sub):
            metr = metrics(logits[b], original, replacement, reader.format_ids)
            metr["paired_clean"] = sham
            metr["delta_log_odds"] = metr["log_odds"] - sham["log_odds"]
            metr["sham_drift"] = sham["log_odds"] - clean["log_odds"]
            results.append(
                dict(
                    **plan,
                    **metr,
                    applied_l2=math.sqrt(sum(float(x) for x in realized[b])),
                )
            )
    return results


def swap(r, i, archive, *, sweep=False, previous=None, save_selection=None):
    item = TRIALS[i]
    seq = r.encode(item["prompt"])
    last = len(seq) - 1
    h, logits = r.capture([seq])
    src_ids = candidate_token_ids(r.tok, item["intermediate"])
    out = dict(item=item, ids=seq, source_forms=src_ids, selected={}, patches=[])
    if previous is not None:
        if (
            previous["item"] != item
            or previous["ids"] != seq
            or previous["source_forms"] != list(src_ids)
        ):
            raise ValueError(f"Saved prompt or source tokens differ on item {i}")
        if "skip" in previous:
            return dict(out, skip=previous["skip"])
        out["selected"] = previous["selected"]
    else:
        if not src_ids or last < 2:
            return dict(out, skip="source unscoreable")
        # Freeze both selections before consulting the counterfactual or output ranks.
        for arm, layers, cap in r.arms:
            ps = list(range(1, last + 1))
            cache = r.cache(h[:, 0], layers, ps)
            out["selected"][arm] = read_queries(
                [cache], [src_ids], ps, layers, cap, archive, arm
            )[0]
            del cache
        if save_selection is not None:
            save_selection(
                {key: out[key] for key in ("item", "ids", "source_forms", "selected")}
            )
            archive.clear()
    original = single_token_ids(r.tok, surface_forms(item["answer"]))
    replacement = single_token_ids(r.tok, surface_forms(item["swap_answer"]))
    src = resolve_swap_token(r.tok, item["intermediate"])[0]
    dst = resolve_swap_token(r.tok, item["swap_to"])[0]
    if not original or not replacement or src is None or dst is None:
        return dict(
            out, skip="counterfactual, original, or answer has no single-token form"
        )
    clean = metrics(logits[0], original, replacement, r.format_ids)
    out.update(
        clean=clean,
        original_ids=original,
        replacement_ids=replacement,
        atom_ids=[src, dst],
    )
    main = atoms(r, src, dst)
    bases = {"main": main}
    nulltoken = next(
        (
            v
            for w in ("pencil", "table", "carpet", "engine")
            if (v := resolve_swap_token(r.tok, w)[0]) is not None
            and v not in (src, dst)
        ),
        None,
    )
    if nulltoken is not None:
        bases["null"] = atoms(r, src, nulltoken)
    ansatoms = [
        resolve_swap_token(r.tok, item[k])[0] for k in ("answer", "swap_answer")
    ]
    if None not in ansatoms:
        bases["answer"] = atoms(r, *ansatoms)
    plans = []
    for arm, layers, cap in r.arms:
        locations = get_sites(i, out["selected"][arm], layers, last)
        joint = locations["joint"]
        if previous is not None:
            saved_joint = [
                patch["sites"]
                for patch in previous.get("patches", [])
                if patch["arm"] == arm and patch["condition"] == "joint_native"
            ]
            if saved_joint and saved_joint != [[list(site) for site in joint]]:
                raise ValueError(
                    f"Replay disagrees with the original joint patch on {i}, {arm}"
                )
            if len(joint) > cap or any(
                not 1 <= pos <= last or layer not in layers for pos, layer in joint
            ):
                raise ValueError(f"Invalid saved tuple for {i}, {arm}")
        counts = Counter(layer for _, layer in joint)
        weights = {layer: count / len(joint) for layer, count in counts.items()}
        selected_prefix = [
            (pos, layer) for layer in counts for pos in range(1, last + 1)
        ]
        dense_prefix = [(pos, layer) for layer in layers for pos in range(1, last + 1)]
        p, l = locations["best_single"][0]
        if l in main:
            A, P = main[l]
            c = h[l, 0, p].float() @ P.T
        else:
            out.setdefault("unmatched", []).append(arm)
            if not sweep:
                continue
        for strength in SWEEP_STRENGTHS if sweep else (1.0,):
            base = dict(arm=arm, strength=strength, direction="main", energy=None)
            if l in main:
                budget = float(((strength * c.flip(-1) - c) @ A.T).norm())
                for name, sites in locations.items():
                    if sites:
                        plans.append(
                            dict(base, condition=name, sites=sites, energy=budget)
                        )
            plans.append(dict(base, condition="joint_native", sites=joint))
            plans.append(dict(base, condition="dense_native", sites=dense_prefix))
            if sweep:
                plans.append(
                    dict(
                        base, condition="selected_layers_native", sites=selected_prefix
                    )
                )
                plans.append(
                    dict(
                        base,
                        condition="selected_layers_weighted",
                        sites=selected_prefix,
                        layer_weights=weights,
                    )
                )
            if l in main:
                for direction in ("null", "answer"):
                    if direction in bases:
                        plans.append(
                            dict(
                                base,
                                condition=direction + "_joint",
                                sites=joint,
                                energy=budget,
                                direction=direction,
                            )
                        )
    out["patches"] = intervene(r, seq, h, plans, bases, original, replacement, clean)
    return out


def swap_sweep(reader, index, archive, previous=None, save_selection=None):
    return swap(
        reader,
        index,
        archive,
        sweep=True,
        previous=previous,
        save_selection=save_selection,
    )
