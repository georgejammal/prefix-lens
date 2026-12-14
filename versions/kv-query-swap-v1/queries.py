"""Follow one frozen key position through every causal attention query."""

from contextlib import contextmanager, ExitStack
from pathlib import Path
from unittest.mock import patch
import hashlib
import json
import time

import numpy as np
import torch
from torch.nn.functional import cosine_similarity
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

import edge
from edge import (
    Capture,
    GRID,
    InterventionHooks,
    _swapped_coordinate_clamp,
    gpu_transfer,
    staged_dispatch,
    staged_to,
    measure,
    save,
)

OUT = edge.ROOT / "results" / "kv-query-swap-v1" / "qwen"
FROZEN = "1cae30d5ed18896c3548f56163f28c224475f4fda86a8202e47b90992d8165b7"


# Apply selected interventions to the query and inspect per-prompt effects.


@contextmanager
def contributions(model, j, p, receiver):
    """Use the prior BF16 decomposition independently on each visible prefix."""
    attn = model.layers[j].self_attn
    assert attn.o_proj.bias is None and not attn.training
    saved = {}
    original = ALL_ATTENTION_FUNCTIONS["sdpa"]

    def observe(module, q, k, v, *args, **kwargs):
        if module is attn:
            assert q.size(0) == 1 and q.size(2) == k.size(2) == v.size(2)
            saved["qkv"] = q[0], k[0], v[0]
        return original(module, q, k, v, *args, **kwargs)

    def gate(module, args, out):
        d = attn.head_dim
        saved["gate"] = out[0].reshape(out.size(1), -1, 2 * d)[:, :, d:].sigmoid()

    def hook(module, args, out):
        q, k, v = saved.pop("qkv")
        gates = saved.pop("gate")
        T = q.size(1)
        assert gates.shape == (T, q.size(0), q.size(-1))
        assert 0 <= p < T - 1
        # For a query at r, only keys 0..r appear in its softmax denominator.
        # Reuse the exact attention-write code from the final-query study.
        cap = Capture(model, [], [j])
        parts, sums = [], []
        for r in range(p, T):
            cap.qkv[j] = (q[:, r : r + 1], k[:, : r + 1], v[:, : r + 1])
            cap.gates[j] = gates[r]
            all_keys = cap.writes(j, np.arange(r + 1), r + 1)
            parts.append(all_keys[p])
            sums.append(all_keys.float().sum(0))
        y = out[0]
        assert y.shape == (1, T, parts[0].numel())
        scores = cosine_similarity(torch.stack(sums), y[0, p:].float(), dim=-1)
        new = receiver(y, torch.stack(parts).float(), scores)
        return (new, *out[1:])

    with ExitStack() as stack:
        ALL_ATTENTION_FUNCTIONS["sdpa"] = observe
        stack.callback(ALL_ATTENTION_FUNCTIONS.__setitem__, "sdpa", original)
        stack.callback(attn.q_proj.register_forward_hook(gate).remove)
        stack.callback(attn.register_forward_hook(hook).remove)
        yield


class Replay:
    """Cache unmodified block inputs. Recompute the entire suffix after the first edit."""

    def __init__(self, run, ids, i, j, p, bases):
        self.run, self.model, self.ids = run, run.model, ids
        self.i, self.j, self.p, self.T = i, j, p, ids.size(1)
        self.bases = bases
        self.args = {}

        def record(y, c, cos):
            self.clean_c = c
            self.cosines = cos.tolist()
            assert min(self.cosines) > 0.97 and np.isfinite(self.cosines).all()
            return y

        with ExitStack() as stack:
            for l, layer in enumerate(self.model.layers):

                def before(mod, args, kw, layer_index=l):
                    assert len(args) == 1 and kw.get("past_key_values") is None
                    self.args[layer_index] = (args[0], kw.copy())

                stack.callback(
                    layer.register_forward_pre_hook(before, with_kwargs=True).remove
                )
            stack.enter_context(contributions(self.model, j, p, record))
            cap = stack.enter_context(
                Capture(self.model, sorted({i, j}), [], whole=True).hooks()
            )
            self.clean = edge.forward(self.model, ids)
        assert len(self.args) == self.model.n_layers
        self.states = cap.states
        self.A = gpu_transfer(bases[j], self.clean_c.device)
        self.P = torch.linalg.pinv(self.A)
        self.reversed = (self.clean_c @ self.P.T).flip(-1)
        self.edits = {}

    def tail(self, start):
        h = self.args[start][0]
        for l in range(start, self.model.n_layers):
            h = self.model.layers[l](h, **self.args[l][1])
        return self.model.unembed(h[0, -1:].float())[0].float()

    def clamp(self, l, dense, k):
        key = l, dense, k
        if key not in self.edits:
            pos = list(range(1, self.T)) if dense else [self.T - 1]
            A = self.bases[l]
            ref = gpu_transfer(self.states[l][pos].float(), A.device)
            self.edits[key] = _swapped_coordinate_clamp(
                A, ref, scale=k, layer=l, positions=pos
            )
        return self.edits[key]

    def intervene(self, scale, first, layers=(), dense=False, full=False):
        """first is the first query receiving a swap, or None for a residual-only control."""
        layers = sorted(set(layers))
        edits = [self.clamp(l, dense, scale) for l in layers]
        stats = {}

        def swap(y, c, cos):
            assert not stats and self.p <= first < self.T
            skip = first - self.p
            # A preceding residual edit may have changed keys, values, queries and gates.
            # Swap toward this query's own clean coordinates, subtract the live ones.
            live = c[skip:]
            delta = (scale * self.reversed[skip:] - live @ self.P.T) @ self.A.T
            new = y.clone()
            before = y[0, first:].float()
            new[0, first:] = (before + delta).to(y.dtype)
            assert torch.equal(y[:, :first], new[:, :first])
            effective = new[0, first:].float() - before
            diagnostics = torch.stack(
                [
                    live.norm(dim=-1),
                    before.norm(dim=-1),
                    delta.norm(dim=-1),
                    effective.norm(dim=-1),
                    (live - self.clean_c[skip:]).norm(dim=-1),
                    cos[skip:],
                ],
                dim=1,
            )
            stats.update(
                first=first,
                last=self.T - 1,
                key=self.p,
                block=self.j,
                by_query=diagnostics.tolist(),
            )
            assert min(row[-1] for row in stats["by_query"]) > 0.97
            return new

        with ExitStack() as stack:
            stack.enter_context(InterventionHooks(self.model, edits))
            if first is not None:
                stack.enter_context(contributions(self.model, self.j, self.p, swap))
            start = min(layers + ([] if first is None else [self.j]))
            logits = edge.forward(self.model, self.ids) if full else self.tail(start)
        assert bool(stats) == (first is not None)
        return logits, stats


def evaluate(run, trial, old, verify):
    s = old["selected"]
    i, j, p = s["i"], s["j"], s["p"]
    b = old["tokens"]
    assert s["pair_coords"][s["winner"]] == [i, j, len(b) - 1 - p]
    assert s["winner"] == s["pair_ranks"].index(min(s["pair_ranks"]))
    assert old["name"] == trial.name and old["prompt"] == trial.prompt
    assert old["sha256"] == FROZEN and old["revision"] == edge.REVS["qwen"]
    assert old["lens"] == list(edge.LENSES["qwen"])
    ids = run.model.encode(trial.prompt, max_length=512)
    assert ids[0].tolist() == b
    result = dict(
        index=old["index"],
        name=old["name"],
        i=i,
        j=j,
        p=p,
        length=len(b),
        winner=s["winner"],
        skip=old["skip"],
        rows=[],
    )
    if not old["rows"]:
        assert old["skip"]
        return result
    base, success = old["original_ids"], old["swap_ids"]
    bases = {l: edge.basis(run, l, old["atom_ids"]) for l in {i, j}}
    replay = Replay(run, ids, i, j, p, bases)

    def score(x):
        return measure(run, x, base, success)

    result.update(clean=score(replay.clean), cosines=replay.cosines)
    assert result["clean"] == old["clean"], (result["clean"], old["clean"])
    if verify:
        # Compare against the prior hook for the last query and against a full
        # forward for the all-query joint swap. No batching of different edits.
        orig = next(
            r for r in old["rows"] if r["method"] == "attention" and r["scale"] == 2
        )
        last = score(replay.intervene(2.0, len(b) - 1)[0])
        assert all(orig[k] == v for k, v in last.items()), (orig, last)
        assert torch.equal(replay.tail(min(i, j)), replay.clean)
        reference = replay.intervene(2.0, p, [i, j], True, full=True)[0]
        result["audit"] = True
    plans = [
        ("all_queries", p, [], False),
        ("later_only", p + 1, [], False),
        ("all_plus_final", p, [i], False),
        ("i_dense", None, [i], True),
        ("all_plus_i_dense", p, [i], True),
        ("all_plus_ij_dense", p, [i, j], True),
    ]
    reused = {}
    for name, first, layers, dense in plans:
        for scale in GRID:
            key = (first, tuple(sorted(set(layers))), dense, scale)
            if key not in reused:
                x, stats = replay.intervene(scale, first, layers, dense)
                if verify and name == "all_plus_ij_dense" and scale == 2:
                    assert torch.equal(x, reference)
                reused[key] = dict(edge=stats, **score(x))
            result["rows"].append(dict(method=name, scale=scale, **reused[key]))
    return result


@torch.no_grad()
def main():
    assert hashlib.sha256(Path(edge.__file__).read_bytes()).hexdigest() == FROZEN
    trials = edge.load_probe_swap_trials(include_controls=False)
    assert len(trials) == 90
    run = edge.load_qwen()
    run.format_mask = torch.tensor(
        sorted(edge.probe_swap_formatting_token_ids(run.model)),
        device=run.device,
        dtype=torch.long,
    )
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    with staged_dispatch(), patch.object(torch.Tensor, "to", staged_to):
        for n, trial in enumerate(trials):
            before = time.monotonic()
            path = OUT / f"{n:03d}.json"
            old_bytes = (edge.OUT / path.name).read_bytes()
            source_hash = hashlib.sha256(old_bytes).hexdigest()
            if path.exists():
                d = json.loads(path.read_bytes())
                assert d["sha256"] == digest and d["frozen_record"] == source_hash
                continue
            result = evaluate(run, trial, json.loads(old_bytes), n < 3 or n % 15 == 0)
            save(path, dict(result, sha256=digest, frozen_record=source_hash))
            print(
                "DONE",
                n + 1,
                trial.name,
                len(result["rows"]),
                round(time.monotonic() - before, 2),
                flush=True,
            )
    print("COMPLETE", len(trials), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    main()
