"""Magnitude and specificity of Qwen swaps using frozen KV-pair selections."""

from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch
import json, hashlib, time
import os
import numpy as np
import torch
from torch.nn.functional import normalize
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
import edge
from edge import gpu_transfer, staged_dispatch, staged_to, save
from methods import CLEAN, plans, shortlist
from queries import FROZEN

HERE = Path(__file__).resolve().parent
OUT = edge.ROOT / "results" / HERE.name / "qwen"
BATCH = int(os.environ.get("SCALE_BATCH", "32"))
DIGEST = hashlib.sha256(
    b"".join((HERE / f).read_bytes() for f in ["sweep.py", "methods.py"])
).hexdigest()


def norm(x):
    return x.norm(dim=-1, keepdim=True)


@contextmanager
def capture_writes(model, j, p, alternate, receiver):
    """Read one column of causal attention and a comparison column, across the batch."""
    a = model.layers[j].self_attn
    original = ALL_ATTENTION_FUNCTIONS["sdpa"]
    memo = {}

    def observe(module, q, k, v, *args, **kw):
        if module is a:
            memo["qkv"] = q, k, v
        return original(module, q, k, v, *args, **kw)

    def gate(module, args, y):
        d = a.head_dim
        memo["gate"] = y.reshape(y.size(0), y.size(1), -1, 2 * d)[..., d:].sigmoid()

    def receive(module, args, out):
        q, k, v = memo.pop("qkv")
        b, h, t, d = q.shape
        assert q.dtype == k.dtype == v.dtype == torch.bfloat16
        assert (
            k.size(2) == t
            and h == k.size(1) * a.num_key_value_groups
            and a.o_proj.bias is None
        )
        # All inputs are unpadded. Never use a key from a later token.
        qg = q.reshape(b, k.size(1), -1, d)
        scores = ((qg @ k.transpose(-1, -2)) * a.scaling).view(b, h, t, t)
        mask = torch.ones(t, t, device=q.device, dtype=torch.bool).triu(1)
        prob = scores.float().masked_fill_(mask, -torch.inf).softmax(-1).to(v.dtype)
        gates = memo.pop("gate")

        def column(idx):
            value = v[:, :, idx].repeat_interleave(a.num_key_value_groups, dim=1)
            weighted = (gates * value[:, None]) * prob[:, :, :, idx].transpose(
                1, 2
            ).unsqueeze(-1)
            return a.o_proj(weighted.flatten(-2)).float()

        key = column(p)
        other = column(alternate)
        # When the chosen key is 0, the first query has no alternative source.
        if p == 0:
            other[:, 0] = key[:, 0]
        edited = receiver(out[0], key, other)
        return (edited, *out[1:])

    with ExitStack() as stack:
        ALL_ATTENTION_FUNCTIONS["sdpa"] = observe
        stack.callback(ALL_ATTENTION_FUNCTIONS.__setitem__, "sdpa", original)
        stack.callback(a.q_proj.register_forward_hook(gate).remove)
        stack.callback(a.register_forward_hook(receive).remove)
        yield


def last(model, ids):
    final = {}

    def record(m, x, y):
        final[0] = y[:, -1].float()

    with model.layers[-1].register_forward_hook(record):
        model.forward(ids)
    return model.unembed(final[0]).float()


class Prompt:
    def __init__(self, run, ids, index, s, atoms):
        self.run = run
        self.ids = ids
        self.i, self.j, self.p = s["i"], s["j"], s["p"]
        i, j, p = self.i, self.j, self.p
        self.T = ids.size(1)
        # A different key visible over the very same queries, fixed before scoring.
        self.alt = int(np.random.default_rng(94127 + index).integers(0, p)) if p else 1
        assert self.alt != p and 0 <= p < self.T - 1
        fixed = set(run.anchors)
        replaced = set(fixed)
        for l in sorted({i, j} - fixed):
            replaced.remove(min(replaced - {i, j}, key=lambda a: (abs(a - l), a)))
            replaced.add(l)
        assert len(replaced) == len(fixed)
        self.sets = {
            "none": set(),
            "final": {i},
            "i": {i},
            "j": {j},
            "ij": {i, j},
            "seven": fixed,
            "union": fixed | {i, j},
            "replace": replaced,
        }

        def record(y, c, other):
            self.y = y[0].float()
            self.c, self.other = c[0], other[0]
            return y

        with (
            edge.Capture(
                run.model, sorted(self.sets["union"]), [], whole=True
            ).hooks() as cap,
            capture_writes(run.model, j, p, self.alt, record),
        ):
            self.clean = last(run.model, ids)[0]
        self.states = cap.states
        self.bases = {}
        for l in sorted(self.states):
            device = self.states[l].device
            A = gpu_transfer(edge.basis(run, l, atoms), device)
            P = torch.linalg.pinv(A)
            self.bases[l] = A, P, (self.states[l].float() @ P.T).flip(-1)
        A, P, _ = self.bases[j]
        self.a, self.pinv = A, P
        self.y_norm = norm(self.y)
        self.h_norm = norm(self.states[j].float())
        self.c_norm = norm(self.c)
        self.coords = self.c @ P.T
        self.other_coords = self.other @ P.T
        self.y_coords = self.y @ P.T
        self.h_coords = self.states[j].float() @ P.T
        # Match the RMS in the actual space where our two vectors are averaged.
        zi = gpu_transfer(self.states[i][-1:].float(), run.device) @ run.maps[i].T
        zc = gpu_transfer(self.c, run.device) @ run.maps[j].T
        self.transport = gpu_transfer(norm(zi) / norm(zc).clamp_min(1e-10), A.device)
        rnd = torch.randn(
            A.shape, generator=torch.Generator().manual_seed(2471 + index)
        ).to(A.device)
        self.random_orthogonal = torch.linalg.qr(rnd - A @ (P @ rnd), mode="reduced").Q
        self.toward = normalize(A[:, 1] - A[:, 0], dim=0)
        self.relative = torch.arange(self.T, device=A.device) - p
        assert torch.isfinite(self.c).all() and (
            p == 0 or not self.c[:p].count_nonzero()
        )

    def residual(self, l, settings):
        A, P, clean_swap = self.bases[l]
        subset = [
            (b, row) for b, row in enumerate(settings) if l in self.sets[row.base]
        ]
        ids = torch.tensor([b for b, _ in subset], device=A.device)
        powers = torch.tensor([row.strength for _, row in subset], device=A.device)[
            :, None, None
        ]
        first = torch.tensor(
            [self.T - 1 if row.base == "final" else 1 for _, row in subset],
            device=A.device,
        )
        pos = torch.arange(self.T, device=A.device)[None, :] >= first[:, None]

        def hook(module, args, h):
            live = h.index_select(0, ids).float()
            change = (powers * clean_swap[None] - live @ P.T) @ A.T
            return h.index_copy(0, ids, (live + change * pos[:, :, None]).to(h.dtype))

        return hook

    def apply(self, settings, y, key, other, stats):
        A, P = self.a, self.pinv
        device = A.device

        def values(x):
            return torch.tensor(x, dtype=torch.float32, device=device)[:, None, None]

        s = values([r.swap for r in settings])
        gain = values([r.factor for r in settings])
        clean = self.coords
        raw = (s * clean.flip(-1) - key @ P.T) @ A.T
        ref = norm(raw)
        ysize = self.y_norm
        safe = self.c_norm.clamp_min(1e-10)
        matched = norm((s * self.h_coords.flip(-1) - self.h_coords) @ A.T)
        magnitudes = {
            "off": torch.zeros_like(ref),
            "gain": gain * ref,
            "output": ref * ysize / safe,
            "residual": ref * self.h_norm / safe,
            "transport": ref * self.transport,
            "matched": matched,
            "fraction": gain * ysize,
        }
        whole = (s * self.y_coords.flip(-1) - y.float() @ P.T) @ A.T
        magnitudes["whole"] = norm(whole)
        directions = {
            "selected": normalize(raw, dim=-1),
            "other_key": normalize(
                (s * self.other_coords.flip(-1) - other @ P.T) @ A.T, dim=-1
            ),
            "toward": self.toward.view(1, 1, -1).expand_as(raw),
            "random_plane": normalize((raw @ P.T) @ self.random_orthogonal.T, dim=-1),
        }
        r = self.relative
        scopes = {
            "all": r >= 0,
            "later": r > 0,
            "last": r == self.T - 1 - self.p,
            "self": r == 0,
        }
        mask = torch.stack([scopes[row.where] for row in settings]).unsqueeze(-1)
        size = torch.stack([magnitudes[row.mode][b] for b, row in enumerate(settings)])
        unit = torch.stack(
            [
                normalize(whole[b], dim=-1)
                if row.mode == "whole"
                else directions[row.direction][b]
                for b, row in enumerate(settings)
            ]
        )
        # Limit any one requested change to the norm of the clean attention output.
        # Apply the same per-query budget to alternative-direction controls.
        budget = torch.minimum(size, ysize) * mask
        delta = unit * budget
        live = y.float()
        new = (live + delta).to(y.dtype)
        actual = norm(new.float() - live)
        stats.append(
            torch.cat(
                (
                    budget,
                    actual,
                    ysize[None].expand_as(ref),
                    (mask & (size > ysize)).float(),
                    mask.float(),
                ),
                dim=2,
            )
        )
        return new

    def run_rows(self, settings):
        active = set().union(*(self.sets[row.base] for row in settings))
        stats = []

        def edit(y, c, alt):
            return self.apply(settings, y, c, alt, stats)

        with ExitStack() as stack:
            for l in sorted(active):
                stack.callback(
                    self.run.model.layers[l]
                    .register_forward_hook(self.residual(l, settings))
                    .remove
                )
            if any(r.mode != "off" for r in settings):
                stack.enter_context(
                    capture_writes(self.run.model, self.j, self.p, self.alt, edit)
                )
            x = last(self.run.model, self.ids.expand(len(settings), -1).contiguous())
        assert torch.isfinite(x).all()
        diag = stats[0].cpu().tolist() if stats else [None] * len(settings)
        return x, diag


def score(run, x, old):
    base = old["original_ids"]
    succ = old["swap_ids"]
    word = x.index_fill(1, run.format_mask, -torch.inf)

    def rank(ids):
        return (
            (1 + (word > word[:, ids].amax(1, keepdim=True)).sum(1)).tolist()
            if ids
            else [-1] * len(x)
        )

    orig = rank(base)
    after = rank(succ)
    gaps = (
        (x[:, succ].amax(1) - x[:, base].amax(1)).tolist() if base else [None] * len(x)
    )
    return [
        dict(
            original_rank=o,
            swap_rank=a,
            gap=g,
            first_word=run.model.tokenizer.decode([t]),
        )
        for o, a, g, t in zip(orig, after, gaps, word.argmax(1).tolist())
    ]


def evaluate(run, trial, old, configs, serial):
    s = old["selected"]
    assert (
        old["name"] == trial.name
        and old["prompt"] == trial.prompt
        and old["sha256"] == FROZEN
    )
    assert s["winner"] == s["pair_ranks"].index(min(s["pair_ranks"]))
    assert s["pair_coords"][s["winner"]] == [
        s["i"],
        s["j"],
        len(old["tokens"]) - 1 - s["p"],
    ]
    result = dict(
        index=old["index"],
        name=old["name"],
        category=trial.category,
        i=s["i"],
        j=s["j"],
        p=s["p"],
        winner=s["winner"],
        skip=old["skip"],
        rows={},
    )
    if old["skip"]:
        return result
    ids = run.model.encode(trial.prompt, max_length=512)
    assert ids[0].tolist() == old["tokens"]
    prompt = Prompt(run, ids, old["index"], s, old["atom_ids"])
    clean = score(run, prompt.clean[None], old)[0]
    result.update(
        alt=prompt.alt, clean=clean, sets={k: sorted(v) for k, v in prompt.sets.items()}
    )
    if serial:
        for row in configs:
            x, d = prompt.run_rows([row])
            result["rows"][row.name] = dict(
                **score(run, x, old)[0], query=d[0] if row.mode != "off" else None
            )
    else:
        # Always include the unedited prompt. Every configuration sees the same batch size.
        assert configs[0] == CLEAN
        for start in range(1, len(configs), BATCH - 1):
            chunk = configs[start : start + BATCH - 1]
            group = [CLEAN] + chunk + [CLEAN] * (BATCH - 1 - len(chunk))
            x, d = prompt.run_rows(group)
            vals = score(run, x[: 1 + len(chunk)], old)
            if start == 1:
                result["paired_clean"] = vals[0]
            assert vals[0] == result["paired_clean"]
            for b, row in enumerate(chunk, 1):
                result["rows"][row.name] = dict(
                    **vals[b], query=d[b] if row.mode != "off" else None
                )
    return result


@torch.no_grad()
def main():
    trials = edge.load_probe_swap_trials(include_controls=False)
    assert len(trials) == 90
    run = edge.load_qwen()
    run.format_mask = torch.tensor(
        sorted(edge.probe_swap_formatting_token_ids(run.model)),
        device=run.device,
        dtype=torch.long,
    )
    configs = plans()
    print("GRID", len(configs) - 1, "batch", BATCH, flush=True)
    eligible = []
    for stage in ("screen", "confirm"):
        if stage == "confirm":
            winners, configs = shortlist(eligible)
            print(
                "WINNERS",
                [
                    (p.name, sum(d[p.name]["swap_rank"] == 1 for d in eligible))
                    for p in winners
                ],
                flush=True,
            )
            save(
                OUT / "selection.json",
                dict(
                    winners=[r.name for r in winners],
                    checks={r.name: r._asdict() for r in configs},
                    sha256=DIGEST,
                    n=len(eligible),
                ),
            )
        eligible = []
        for n, trial in enumerate(trials):
            path = OUT / stage / f"{n:03d}.json"
            raw = (edge.OUT / path.name).read_bytes()
            fingerprint = hashlib.sha256(raw).hexdigest()
            if path.exists():
                d = json.loads(path.read_bytes())
                assert d["sha256"] == DIGEST and d["frozen"] == fingerprint
            else:
                start = time.monotonic()
                with staged_dispatch(), patch.object(torch.Tensor, "to", staged_to):
                    d = evaluate(
                        run, trial, json.loads(raw), configs, stage == "confirm"
                    )
                d.update(
                    sha256=DIGEST,
                    frozen=fingerprint,
                    batch=BATCH if stage == "screen" else 1,
                )
                save(path, d)
                print(
                    "DONE",
                    stage,
                    n + 1,
                    trial.name,
                    len(d["rows"]),
                    round(time.monotonic() - start, 2),
                    flush=True,
                )
            if d["rows"] and d.get("paired_clean", d["clean"])["original_rank"] == 1:
                eligible.append(d["rows"])
        print("COMPLETE", stage, len(eligible), "eligible", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    main()
