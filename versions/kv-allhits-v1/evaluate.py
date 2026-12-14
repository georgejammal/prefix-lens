"""Joint interventions on all successful Qwen Prefix Lens pairs."""

from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import hashlib, json, time
import torch
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
import sweep
from sweep import edge, score, last, staged_dispatch, staged_to, save
from plans import ROWS, NATIVE, GRID, SCOPES, FROZEN, select, masks

HERE = Path(__file__).resolve().parent
OUT = edge.ROOT / "results" / HERE.name / "qwen"
sha = lambda raw: hashlib.sha256(raw).hexdigest()
DIGEST = sha((HERE / "plans.py").read_bytes() + (HERE / "evaluate.py").read_bytes())
M = len(NATIVE)


def contributions(a, q, k, v, gate, P):
    """Return [batch,query,key,2] coordinates of each separate gated write."""
    b, h, t, d = q.shape
    assert k.size(2) == t and h == k.size(1) * a.num_key_value_groups
    assert q.dtype == k.dtype == v.dtype == torch.bfloat16 and a.o_proj.bias is None
    dots = (q.reshape(b, k.size(1), -1, d) @ k.transpose(-1, -2)) * a.scaling
    mask = torch.ones(t, t, dtype=torch.bool, device=q.device).triu(1)
    probs = (
        dots.view(b, h, t, t)
        .float()
        .masked_fill_(mask, -torch.inf)
        .softmax(-1)
        .to(v.dtype)
    )
    values = v.repeat_interleave(a.num_key_value_groups, 1).transpose(1, 2)
    # Keep BF16 per-key projection before reducing in the two-dimensional plane.
    gated = gate[:, :, None] * values[:, None]
    gated.mul_(probs.permute(0, 2, 3, 1).unsqueeze(-1))
    return a.o_proj(gated.flatten(-2)).float() @ P.T


def control_sizes(clean, weight, A):
    # Clean requested squared L2 for each strength and scope, plus site counts.
    # Attention changes meeting at one query are summed before measuring L2.
    ref = clean[M::4]
    s = ref.new_tensor(GRID)[:, None, None, None]
    change = (s * ref.flip(-1)[None] - ref[None]) @ A.T
    return change.square().sum((2, 3)), weight[M::4].sum(1)


def correct(y, A, P, Q, clean, live, weight, strength, units):
    # Native clamps use clean swapped coordinates, allowing for upstream edits.
    # clean and live are two coordinates in the same (possibly oblique)
    # concept basis. Earlier edits may have changed these live coordinates.
    # Set the goal from the original pass, then replace just the live plane.
    # Scaling the whole difference would define a different intervention.
    delta = (strength * clean.flip(-1) - live) @ A.T
    # Normalize only the auxiliary controls. Match the total requested energy
    # separately for block outputs and attention, within each scope.
    x = delta[M:]
    sizes = weight[M:].sqrt() * units[:, None]
    scale = sizes.unsqueeze(-1)
    unit = torch.nn.functional.normalize(x, dim=-1, eps=1e-20)
    null = unit[3::4]
    # Orthogonal plane preserves the two-dimensional change magnitude.
    rotated = (null @ P.T) @ Q.T
    unit[3::4] = torch.nn.functional.normalize(rotated, dim=-1, eps=1e-20)
    delta[M:] = unit * scale
    new = (y.float() + delta).to(y.dtype)
    observed = (new.float() - y.float()).square().sum((1, 2))
    return new, torch.stack((delta.square().sum((1, 2)), observed), dim=1)


class Joint:
    def __init__(self, run, ids, old, plan):
        self.run, self.ids = run, ids
        H, E = masks(plan, ids.size(1))
        self.records = {}
        self.bases = {}
        self.masks = {}
        self.units = {}
        self.stats = {}
        self.qkv = {}
        self.gate = {}
        self.attn_layers = set()
        gen = torch.Generator().manual_seed(777062 + old["index"])
        for l in range(63):
            block = run.model.layers[l]
            dev = next(block.parameters()).device
            A = edge.gpu_transfer(edge.basis(run, l, old["atom_ids"]), dev)
            P = torch.linalg.pinv(A)
            z = torch.randn(A.shape, generator=gen).to(dev)
            Q = torch.linalg.qr(z - A @ (P @ z), mode="reduced").Q
            self.bases[l] = (A, P, Q)
            self.masks["H", l] = H[l].to(device=dev, dtype=torch.float32)
            if l in run.blocks:
                self.attn_layers.add(l)
                self.masks["E", l] = E[l].to(device=dev, dtype=torch.float32)
        self.original = self.forward(None)
        assert len(self.records) == 63 + len(run.blocks)
        # Cache per-site budgets for every strength once on each participating GPU.
        for kind in ("H", "E"):
            parts = {}
            for (k, l), (clean, weight) in self.records.items():
                if k != kind:
                    continue
                A = self.bases[l][0]
                squared, count = control_sizes(clean, weight, A)
                parts.setdefault(A.device, []).append(
                    torch.cat([squared, count[None]], dim=0)
                )
            total = sum(torch.stack(v).sum(0).cpu() for v in parts.values())
            assert (total[-1] > 0).all() and torch.isfinite(total).all()
            u = (total[:-1] / total[-1]).sqrt().repeat_interleave(4, dim=1)
            for device in parts:
                self.units[kind, device] = u.to(device)

    def apply(self, kind, l, y, features):
        A, P, Q = self.bases[l]
        mask = self.masks[kind, l]
        if kind == "H":
            coords = (y.float() @ P.T) * mask.unsqueeze(-1)
            weight = mask
        else:
            # P is linear, so summing the selected coordinates before applying A
            # is exactly the sum of their individual corrections in real arithmetic.
            coords = (features * mask.unsqueeze(-1)).sum(2)
            weight = mask.sum(2)
        if self.stage is None:
            self.records[kind, l] = coords, weight
            return y
        clean, weight = self.records[kind, l]
        units = self.units[kind, A.device][self.stage]
        updated, stats = correct(
            y, A, P, Q, clean, coords, weight, GRID[self.stage], units
        )
        self.stats.setdefault((kind, A.device), []).append(stats)
        return updated

    def forward(self, stage):
        self.stage = stage
        self.stats = {}
        original = ALL_ATTENTION_FUNCTIONS["sdpa"]

        def observe(module, q, k, v, *args, **kw):
            l = module.layer_idx
            if l in self.attn_layers:
                self.qkv[l] = (q, k, v)
            return original(module, q, k, v, *args, **kw)

        def capture_gate(l, module, args, out):
            d = self.run.model.layers[l].self_attn.head_dim
            self.gate[l] = out.reshape(out.size(0), out.size(1), -1, 2 * d)[
                ..., d:
            ].sigmoid()

        def attention(l, a, args, out):
            features = contributions(
                a, *self.qkv.pop(l), self.gate.pop(l), self.bases[l][1]
            )
            return (self.apply("E", l, out[0], features), *out[1:])

        def residual(l, module, args, out):
            if isinstance(out, tuple):
                return (self.apply("H", l, out[0], None), *out[1:])
            return self.apply("H", l, out, None)

        from functools import partial

        with ExitStack() as stack:
            ALL_ATTENTION_FUNCTIONS["sdpa"] = observe
            stack.callback(ALL_ATTENTION_FUNCTIONS.__setitem__, "sdpa", original)
            for l in range(63):
                block = self.run.model.layers[l]
                stack.callback(block.register_forward_hook(partial(residual, l)).remove)
                if l in self.attn_layers:
                    a = block.self_attn
                    stack.callback(
                        a.q_proj.register_forward_hook(partial(capture_gate, l)).remove
                    )
                    stack.callback(
                        a.register_forward_hook(partial(attention, l)).remove
                    )
            batch = 1 if stage is None else len(ROWS)
            x = last(self.run.model, self.ids.expand(batch, -1).contiguous())
        assert not self.gate and not self.qkv and torch.isfinite(x).all()
        return x

    def diagnostics(self):
        diag = {}
        for kind in ("H", "E"):
            mat = sum(
                torch.stack(v).sum(0).cpu()
                for (k, _), v in self.stats.items()
                if k == kind
            ).sqrt()
            assert (
                mat.shape == (len(ROWS), 2)
                and torch.isfinite(mat).all()
                and (mat[0] == 0).all()
            )
            diag[kind] = mat.tolist()
        return diag


@torch.no_grad()
def main():
    assert sha(Path(edge.__file__).read_bytes()) == FROZEN
    assert (
        sha(Path(sweep.__file__).read_bytes())
        == "9d5a6f757b2ae71c84f3f62651feef0f6051d9a92553cddac83b84082b54b1a2"
    )
    trials = edge.load_probe_swap_trials(include_controls=False)
    assert len(trials) == 90
    todo = []
    for n, trial in enumerate(trials):
        raw = (edge.OUT / f"{n:03d}.json").read_bytes()
        old = json.loads(raw)
        assert (
            old["index"] == n
            and trial.name == old["name"]
            and trial.prompt == old["prompt"]
        )
        if not old["skip"] and old["clean"]["original_rank"] == 1:
            assert old["revision"] == edge.REVS["qwen"]
            todo.append((old, sha(raw), select(old)))
    assert (
        len(todo) == 67 and sum(d["clean"]["swap_rank"] > 5 for d, _, _ in todo) == 58
    )
    print("PREFLIGHT", len(todo), GRID, ROWS)
    run = edge.load_qwen()
    run.format_mask = torch.tensor(
        sorted(edge.probe_swap_formatting_token_ids(run.model)),
        device=run.device,
        dtype=torch.long,
    )
    for ix, (old, fingerprint, plan) in enumerate(todo, 1):
        n = old["index"]
        path = OUT / f"{n:03d}.json"
        if path.exists():
            res = json.loads(path.read_bytes())
            assert res["digest"] == DIGEST and res["frozen"] == fingerprint
            continue
        start = time.monotonic()
        with staged_dispatch(), patch.object(torch.Tensor, "to", staged_to):
            ids = run.model.encode(old["prompt"], max_length=512)
            assert ids[0].tolist() == old["tokens"]
            prompt = Joint(run, ids, old, plan)
            clean = score(run, prompt.original, old)[0]
            res = dict(
                index=n,
                name=old["name"],
                source=old["source"],
                target=old["target"],
                digest=DIGEST,
                frozen=fingerprint,
                plan=plan,
                archived_clean=old["clean"],
                clean=clean,
                rows=[],
            )
            for step, s in enumerate(GRID):
                out = score(run, prompt.forward(step), old)
                if step == 0:
                    res["paired_clean"] = out[0]
                assert res["paired_clean"] == out[0]
                diag = prompt.diagnostics()
                for r, name in enumerate(ROWS[1:], 1):
                    res["rows"].append(
                        dict(
                            method=name,
                            strength=s,
                            **out[r],
                            residual_l2=diag["H"][r],
                            attention_l2=diag["E"][r],
                        )
                    )
            del prompt
        assert len(res["rows"]) == len(GRID) * (len(ROWS) - 1)
        save(path, res)
        print(
            "DONE",
            ix,
            "/67",
            n,
            old["name"],
            "hits",
            len(plan["hits"]),
            "H",
            len(plan["current"]),
            "E",
            len(plan["edges"]),
            "ranks",
            clean["original_rank"],
            out[0]["original_rank"],
            "secs",
            round(time.monotonic() - start, 2),
            "peak_GB",
            [round(torch.cuda.max_memory_allocated(i) / 1e9, 2) for i in range(2)],
            flush=True,
        )
    print("COMPLETE 67")


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    main()
