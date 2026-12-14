"""A paired causal test of the two components of a frozen 1,000-pair KV readout."""

import hashlib
import json
from contextlib import ExitStack
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch
from torch.nn.functional import cosine_similarity

from experiment import (
    ROOT,
    REVS,
    LENSES,
    NAMES,
    save,
    local_checkpoint,
    hf_hub_download,
    get_hf_model,
    load_lens_file,
    all_non_semantic_token_ids,
)
from types import SimpleNamespace
from hlens.device import staged_dispatch, gpu_transfer
from stock import staged_to
from reader import Capture, sample, rms, SEED
from jpp_eval import native_logits, target_ranks
from lens_evals.eval_utils import (
    candidate_token_ids,
    resolve_swap_token,
    single_token_ids,
)
from lens_evals.causal_evals.probe_swap import (
    PROBE_SWAP_SCALES,
    load_probe_swap_trials,
    probe_swap_formatting_token_ids,
)
from lens_evals.causal_evals.runner import _swapped_coordinate_clamp
from workspace_lens.interventions.hooks import InterventionHooks
from workspace_lens.interventions.interventions import NEAR_PARALLEL_ABS_COSINE

OUT = ROOT / "results" / "kv-edge-swap-v1" / "qwen"
CONTROL_SEED = 20261213
GRID = tuple(map(float, PROBE_SWAP_SCALES))
assert GRID == (0.5, 1.0, 2.0, 4.0)


# Intervene on a current state or an isolated attention contribution and compare dense
# edits.


def forward(model, ids):
    # Same final-residual decoding as the stock SwapEvalRunner.
    final = model.n_layers - 1
    with Capture(model, [final], []).hooks() as cap:
        model.forward(ids)
    return model.unembed(cap.states[final].float())[0].float()


def record(run, ids):
    # Record the actual native attention output to check our decomposition.
    length = ids.size(1)
    outputs = {}
    with ExitStack() as hooks:
        cap = hooks.enter_context(
            Capture(run.model, range(run.n), run.blocks, whole=True).hooks()
        )
        for j in run.blocks:

            def see(module, inputs, out, layer=j):
                outputs[layer] = out[0, -1].float()

            hooks.callback(
                run.model.layers[j].self_attn.o_proj.register_forward_hook(see).remove
            )
        clean = forward(run.model, ids)
    writes = {}
    checks = []
    for j in run.blocks:
        assert j in cap.gates and run.model.layers[j].self_attn.o_proj.bias is None
        writes[j] = cap.writes(j, np.arange(length), length)
        checks.append(
            float(cosine_similarity(writes[j].float().sum(0), outputs[j], dim=0))
        )
    assert min(checks) > 0.97 and np.isfinite(checks).all(), checks
    return clean, cap.states, writes, checks


def choose(run, index, states, writes, source_ids):
    # Only the original intermediate concept is visible here. First minimum wins.
    total = states[0].size(0)
    coords = sample(run.n, run.blocks, total, index, budget=1007)
    assert coords.shape == (1000, 3) and len(np.unique(coords, axis=0)) == 1000
    assert (coords[:, 2] >= 1).all() and (coords[:, 2] < total).all()
    h = torch.cat([gpu_transfer(states[l][-1:], run.device) for l in range(run.n)])
    w = torch.stack([gpu_transfer(writes[j], run.device) for j in run.blocks])
    z = torch.bmm(h.float()[:, None], run.bank.transpose(1, 2)).squeeze(1)
    # lag 1 must be the immediately preceding token, never the current token.
    m = run.bank[run.blocks]
    v = torch.bmm(w[:, :-1].flip(1).float().contiguous(), m.transpose(1, 2))
    b = np.searchsorted(run.blocks, coords[:, 1])
    left = coords[:, 0]
    right = b * (total - 1) + coords[:, 2] - 1
    v = v.flatten(0, 1)
    mixture = 0.5 * rms(z[left]) + 0.5 * rms(v[right])

    def ranks(vec):
        return (
            torch.cat(
                [
                    target_ranks(native_logits(run.model, x, run.mask), source_ids)
                    for x in vec.split(100)
                ]
            )
            .cpu()
            .numpy()
        )

    scores = ranks(mixture)
    winner = int(scores.argmin())
    i, j, lag = coords[winner].tolist()
    p = total - 1 - lag
    assert 0 <= p < total - 1
    # Singleton scores are computed after freezing, for diagnostics only.
    unique_left, li = np.unique(left, return_inverse=True)
    unique_right, ri = np.unique(right, return_inverse=True)
    a = ranks(z[unique_left])[li]
    c = ranks(v[unique_right])[ri]
    rng = np.random.default_rng(CONTROL_SEED + index)
    alt_p = int(rng.choice([q for q in range(total - 1) if q != p]))
    alt_j = int(rng.choice([l for l in run.blocks if l != j]))
    return dict(
        i=i,
        j=j,
        p=p,
        lag=lag,
        random_p=alt_p,
        random_j=alt_j,
        winner=winner,
        source_rank=int(scores[winner]),
        current_rank=int(a[winner]),
        attention_rank=int(c[winner]),
        best_current=int(a.min()),
        best_attention=int(c.min()),
        n_tied=int((scores == scores.min()).sum()),
        pair_coords=coords.tolist(),
        pair_ranks=scores.tolist(),
        current_ranks=a.tolist(),
        attention_ranks=c.tolist(),
    )


def basis(run, layer, token_ids):
    # Match J++'s two separate matrix-vector products and its unit atoms.
    atoms = []
    for token in token_ids:
        x = run.model._lm_head.weight[token].float() @ run.maps[layer]
        atoms.append(x / x.norm())
    assert abs(float(atoms[0] @ atoms[1])) <= NEAR_PARALLEL_ABS_COSINE
    return gpu_transfer(torch.stack(atoms, dim=1), run.model.input_device)


def edit_attention(run, stack, j, p, clean, A, scale, stats):
    """Replace just p's contribution to attention at the final query, before residual addition."""
    length = clean.size(0)
    assert 0 <= p < length - 1
    live = stack.enter_context(Capture(run.model, [], [j]).hooks())
    A = gpu_transfer(A, clean.device)
    P = torch.linalg.pinv(A)
    goal = None if scale is None else scale * (clean[p : p + 1].float() @ P.T).flip(-1)

    def change(module, args, out):
        assert not stats and isinstance(out, tuple)
        y = out[0]
        assert y.shape == (1, length, A.size(0))
        # If i < j, the current-state edit can change this query and gate.
        # Swap toward clean coordinates, subtract the live coordinates.
        c = live.writes(j, np.arange(length), length)[p : p + 1].float()
        delta = -c if goal is None else (goal - c @ P.T) @ A.T
        updated = y.clone()
        original = y[0, -1:].float()
        updated[0, -1:] = (original + delta).to(y.dtype)
        actual = updated[0, -1:].float() - original
        stats.update(
            layer=j,
            position=p,
            contribution_norm=float(c.norm()),
            output_norm=float(original.norm()),
            delta_norm=float(delta.norm()),
            effective_norm=float(actual.norm()),
            changed=int(actual.count_nonzero()),
            difference_from_clean=float((c - clean[p : p + 1].float()).norm()),
        )
        return (updated, *out[1:])

    # Calling o_proj in live.writes cannot recurse into this outer attention hook.
    stack.callback(run.model.layers[j].self_attn.register_forward_hook(change).remove)


def intervene(run, ids, states, writes, bases, layers, dense, edge, scale):
    pos = list(range(1, ids.size(1))) if dense else [ids.size(1) - 1]
    edits = []
    for layer in layers:
        A = bases[layer]
        reference = gpu_transfer(states[layer][pos].float(), A.device)
        edits.append(
            _swapped_coordinate_clamp(
                A, reference, scale=scale, layer=layer, positions=pos
            )
        )
    stats = {}
    with ExitStack() as stack:
        stack.enter_context(InterventionHooks(run.model, edits))
        if edge is not None:
            j, p = edge
            edit_attention(run, stack, j, p, writes[j], bases[j], scale, stats)
        logits = forward(run.model, ids)
    assert bool(stats) == (edge is not None)
    return logits, stats


def measure(run, x, baseline, success):
    assert torch.isfinite(x).all()
    word = x.index_fill(0, run.format_mask, -torch.inf)

    def rank(tokens):
        if not tokens:
            return -1
        peak = word[tokens].max()
        assert torch.isfinite(peak)
        return 1 + int((word > peak).sum())

    return dict(
        original_rank=rank(baseline),
        swap_rank=rank(success),
        gap=float(x[success].max() - x[baseline].max()) if baseline else None,
        first_word=run.model.tokenizer.decode([int(word.argmax())]),
    )


def evaluate(run, index, trial):
    tok = run.model.tokenizer
    ids = run.model.encode(trial.prompt, max_length=512)
    src = candidate_token_ids(tok, trial.source)
    result = dict(
        index=index,
        name=trial.name,
        source=trial.source,
        prompt=trial.prompt,
        tokens=ids[0].tolist(),
        rows=[],
        skip=None,
    )
    if not src:
        return dict(result, skip="unresolved source")
    clean, states, writes, checks = record(run, ids)
    s = choose(run, index, states, writes, src)
    i, j, p = s["i"], s["j"], s["p"]
    s["earlier_token"] = tok.decode([int(ids[0, p])])
    result.update(selected=s, reconstruction_cosines=checks)
    # Resolve the counterfactual and answers only after fixing the pair.
    source = resolve_swap_token(tok, trial.source)[0]
    target = resolve_swap_token(tok, trial.target)[0]
    baseline = single_token_ids(tok, trial.baseline_surfaces)
    success = single_token_ids(tok, trial.success_surfaces)
    result.update(
        target=trial.target,
        original_ids=baseline,
        swap_ids=success,
        atom_ids=[source, target],
    )
    if source is None or target is None or not success:
        return dict(result, skip="unresolved atom or replacement answer")
    result["clean"] = measure(run, clean, baseline, success)
    layers = set(run.anchors) | {i, j, s["random_j"]}
    bases = {l: basis(run, l, [source, target]) for l in sorted(layers)}
    # Random controls keep the selected current state and vary one source coordinate.
    plans = [
        ("vanilla", run.anchors, True, None),
        ("selected_dense", sorted({i, j}), True, None),
        ("current", [i], False, None),
        ("attention", [], False, (j, p)),
        ("both", [i], False, (j, p)),
        ("random_token", [i], False, (j, s["random_p"])),
        ("random_layer", [i], False, (s["random_j"], p)),
        ("remove", [], False, (j, p)),
    ]
    for method, ls, dense, edge in plans:
        for scale in GRID if method != "remove" else (None,):
            x, diagnostics = intervene(
                run, ids, states, writes, bases, ls, dense, edge, scale
            )
            scores = measure(run, x, baseline, success)
            result["rows"].append(
                dict(
                    method=method,
                    scale=scale,
                    residual_layers=ls,
                    dense=dense,
                    edge=diagnostics,
                    **scores,
                )
            )
    return result


def load_qwen():
    # Shard the frozen checkpoint. Reserve space on the last card for all 63 maps.
    count = torch.cuda.device_count()
    bounds = {4: (17, 36, 54), 2: (36,)}[count]
    name = NAMES["qwen"]
    folder = (
        ROOT
        / "hf/hub"
        / ("models--" + name.replace("/", "--"))
        / "snapshots"
        / REVS["qwen"]
    )
    hub, file, revision = LENSES["qwen"]
    lens_file = hf_hub_download(hub, file, revision=revision, local_files_only=True)
    print("CACHE", count, torch.cuda.get_device_name(), flush=True)
    folder, lens_file = local_checkpoint(folder, lens_file)
    placement = {
        "model.embed_tokens": 0,
        "model.rotary_emb": 0,
        "model.norm": count - 1,
        "lm_head": count - 1,
    }
    placement.update(
        {f"model.layers.{i}": sum(i >= end for end in bounds) for i in range(64)}
    )
    print("LOADING", folder, flush=True)
    model = get_hf_model(folder, device_map=placement, attn_implementation="sdpa")
    model._hf_model.eval()
    device = model._lm_head.weight.device
    vocab, dim = model._lm_head.weight.shape
    assert model._lm_head.weight.dtype == torch.bfloat16 and dim == 5120
    jl = load_lens_file(lens_file, hf_model_name=name)
    bank = torch.empty((63, dim, dim), device=device, dtype=torch.float32)
    assert sorted(jl.jacobians_L_dict_FN) == list(range(63))
    for l, m in jl.jacobians_L_dict_FN.items():
        bank[l].copy_(m)
    blocks = [l for l in range(63) if hasattr(model.layers[l], "self_attn")]
    assert blocks == list(range(3, 63, 4))
    mask = torch.tensor(
        sorted(all_non_semantic_token_ids(model.tokenizer, vocab)),
        device=device,
        dtype=torch.long,
    )
    print(
        "READY",
        blocks,
        "GB",
        [round(torch.cuda.memory_allocated(i) / 1e9, 2) for i in range(count)],
        flush=True,
    )
    return SimpleNamespace(
        model=model,
        device=device,
        n=63,
        anchors=list(range(8, 64, 8)),
        blocks=blocks,
        bank=bank,
        maps={l: bank[l] for l in range(63)},
        mask=mask,
    )


@torch.no_grad()
def main():
    trials = load_probe_swap_trials(include_controls=False)
    assert len(trials) == 90
    run = load_qwen()
    torch.cuda.empty_cache()
    run.format_mask = torch.tensor(
        sorted(probe_swap_formatting_token_ids(run.model)),
        dtype=torch.long,
        device=run.device,
    )
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    with staged_dispatch(), patch.object(torch.Tensor, "to", staged_to):
        for index, trial in enumerate(trials):
            path = OUT / f"{index:03d}.json"
            if path.exists():
                old = json.loads(path.read_text())
                assert old["sha256"] == digest and old["name"] == trial.name
                continue
            start = time.monotonic()
            d = evaluate(run, index, trial)
            d.update(
                sha256=digest,
                revision=REVS["qwen"],
                lens=LENSES["qwen"],
                pair_seed=SEED + index,
                control_seed=CONTROL_SEED + index,
            )
            save(path, d)
            print(
                "DONE",
                index + 1,
                trial.name,
                len(d["rows"]),
                d["skip"],
                round(time.monotonic() - start, 2),
                "seconds",
                flush=True,
            )
    print("COMPLETE", len(trials), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    main()
