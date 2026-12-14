"""Full-width OLMo suffix derivatives with resumable groups of benchmark items."""

import argparse
import json
import os
import torch
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.olmo3.modeling_olmo3 import (
    Olmo3DecoderLayer,
    Olmo3RotaryEmbedding,
)

from ha_engine import jet, token_pair, rules
from od_common import DATA, SNAP, LAYERS, cohort, load, save

OFFSETS = (1, 2, 4)
CHUNK = 32


# Repeat curvature estimation, depth interpolation and tuned decoding on OLMo with model-
# specific normalization.


class Blocks:
    def __init__(self, source):
        self.config = AutoConfig.from_pretrained(SNAP, local_files_only=True)
        self.config._attn_implementation = "eager"
        self.index = json.loads((SNAP / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        self.cache = {}
        # Reserve GPU workspace for batched first and second directional derivatives.
        free, _ = torch.cuda.mem_get_info()
        self.cache_from = max(
            source + 1, 32 - max(0, int((free - 9 * 2**30) // (900 * 2**20)))
        )

    def get(self, idx):
        if idx in self.cache:
            return self.cache[idx]
        prefix = f"model.layers.{idx}."
        with torch.device("meta"):
            block = Olmo3DecoderLayer(self.config, idx)
        weights = {}
        names = [name for name in self.index if name.startswith(prefix)]
        for shard in sorted({self.index[name] for name in names}):
            with safe_open(SNAP / shard, framework="pt", device="cpu") as f:
                for name in names:
                    if self.index[name] == shard:
                        weights[name[len(prefix) :]] = f.get_tensor(name).to(
                            "cuda", dtype=torch.float32
                        )
        block.load_state_dict(weights, strict=True, assign=True)
        block.eval().requires_grad_(False)
        if idx >= self.cache_from:
            self.cache[idx] = block
        return block


def arguments(cfg, x):
    length = x.shape[1]
    pos = torch.arange(length, device=x.device)[None]
    delta = pos.T - pos
    rope = Olmo3RotaryEmbedding(cfg).to(x.device)
    args = {}
    for kind in set(cfg.layer_types):
        visible = delta >= 0
        if kind == "sliding_attention":
            visible = visible & (delta < cfg.sliding_window)
        mask = torch.zeros(
            (length, length), device=x.device, dtype=x.dtype
        ).masked_fill(~visible, float("-inf"))[None, None]
        args[kind] = dict(
            position_ids=pos,
            position_embeddings=rope(x, pos, kind),
            attention_mask=mask,
            use_cache=False,
        )
    return args


def apply_chunk(model, source, acts, positions, directions, s, mode, smoke=False):
    x = acts[source].unsqueeze(0).float().cuda()
    n, _, d = directions.shape
    length = x.shape[1]
    args = arguments(model.config, x)
    v = torch.zeros(n, length, d)
    a = torch.zeros_like(v)
    v[:, s] = directions[:, 0]
    first = torch.zeros(n, 3, d)
    mixed = torch.zeros_like(first)
    valid = torch.zeros(n, 3, dtype=torch.bool)
    minimum_cos = 1.0
    for b in range(source + 1, 32):
        block = model.get(b)
        kwargs = args[model.config.layer_types[b]]

        def f(z):
            return block(z, **kwargs)

        with rules(block, mode):
            next_x = f(x)
            if b == source + 1:
                minimum_cos = float(
                    torch.nn.functional.cosine_similarity(
                        next_x[0], acts[b].float().cuda()
                    ).min()
                )
                if minimum_cos < 0.985:
                    raise ValueError(f"OLMo block {b} replay cosine {minimum_cos}")
            nv = torch.empty_like(v)
            na = torch.empty_like(a)
            batch = 4
            i = 0
            while i < n:
                sl = slice(i, min(i + batch, n))
                xb = x.expand(sl.stop - i, -1, -1).contiguous()
                try:
                    _, dy, ddy = jet(f, xb, v[sl].cuda(), a[sl].cuda())
                    nv[sl] = dy.cpu()
                    na[sl] = ddy.cpu()
                    if b == source + 1:
                        for k, lag in enumerate(OFFSETS):
                            if s - lag < 16:
                                continue
                            u, w = token_pair(
                                f,
                                xb,
                                directions[sl, 0].cuda(),
                                directions[sl, k + 1].cuda(),
                                s,
                                lag,
                            )
                            valid[sl, k] = positions[sl] >= lag
                            first[sl, k] = u.cpu() * valid[sl, k, None]
                            mixed[sl, k] = w.cpu() * valid[sl, k, None]
                    i = sl.stop
                except torch.OutOfMemoryError:
                    if batch == 1:
                        raise
                    batch = max(1, batch // 2)
                    torch.cuda.empty_cache()
        if not (torch.isfinite(nv).all() and torch.isfinite(na).all()):
            raise FloatingPointError(f"nonfinite OLMo derivative at {b}, {mode}")
        x, v, a = next_x, nv, na
        if smoke:
            break
    result = dict(
        self_h=0.5 * a[:, s : length - 1].sum(1), first=first, mixed=mixed, valid=valid
    )
    if not all(
        torch.isfinite(result[key]).all() for key in ("self_h", "first", "mixed")
    ):
        raise FloatingPointError("nonfinite OLMo correction")
    if smoke:
        assert result["self_h"].norm() > 0
        if valid.any():
            assert result["mixed"].norm() > 0 and result["first"].norm() > 0
        print("pinned replay", source, mode, "cos", minimum_cos, flush=True)
    return result


def calc_point(layer, index, smoke=False):
    meta = json.loads((DATA / "metadata.json").read_text())
    doc, s = meta["points"][index]
    out = DATA / "corrections"
    name = lambda mode: f"L{layer:02d}-N{index:02d}-{mode}"
    if not smoke and all((out / (name(m) + ".pt")).is_file() for m in ("plain", "lrp")):
        return
    h, keys, _, positions = cohort(layer)
    dirs = h - load(DATA / "means.pt")[layer]
    acts = load(DATA / f"doc-{doc:02d}.pt")["h"]
    if smoke:
        dirs, positions = dirs[:2], positions[:2]
    model = Blocks(layer)
    for mode in ("plain", "lrp"):
        dest = out / (name(mode) + ".pt")
        if not smoke and dest.exists():
            continue
        chunks = []
        for start in range(0, len(dirs), CHUNK):
            p = DATA / "progress" / name(mode) / f"items-{start:03d}.pt"
            chunkkeys = keys[start : start + CHUNK]
            if smoke or not p.exists():
                obj = apply_chunk(
                    model,
                    layer,
                    acts,
                    positions[start : start + CHUNK],
                    dirs[start : start + CHUNK],
                    s,
                    mode,
                    smoke,
                )
                if smoke:
                    continue
                save(dict(**obj, keys=chunkkeys), p)
                print("saved", name(mode), start, flush=True)
            part = load(p)
            assert part["keys"] == chunkkeys
            chunks.append((p, part))
        if smoke:
            continue
        result = {
            k: torch.cat([part[k] for _, part in chunks])
            for k in ("self_h", "first", "mixed", "valid")
        }
        save(
            dict(
                **result, keys=keys, layer=layer, index=index, mode=mode, point=(doc, s)
            ),
            dest,
        )
        assert load(dest)["keys"] == keys
        for p, _ in chunks:
            p.unlink(missing_ok=True)


def test_second_derivatives():
    """Compare frozen-rule and ordinary jets to independent reverse-over-reverse projections."""
    cfg = AutoConfig.from_pretrained(SNAP, local_files_only=True)
    cfg.hidden_size = 32
    cfg.intermediate_size = 64
    cfg.num_attention_heads = 4
    cfg.num_key_value_heads = 4
    cfg.head_dim = 8
    cfg._attn_implementation = "eager"
    torch.manual_seed(17)
    x = torch.randn(1, 12, 32, device="cuda", requires_grad=True)
    u, w = torch.randn_like(x) * 0.1, torch.randn_like(x) * 0.1
    for b in (0, 3):
        block = Olmo3DecoderLayer(cfg, b).cuda().eval().requires_grad_(False)
        opts = arguments(cfg, x.detach())[cfg.layer_types[b]]

        def f(z):
            return block(z, **opts)

        for mode in ("plain", "lrp"):
            with rules(block, mode):
                _, v, h = jet(f, x, u, torch.zeros_like(u))
                linear = torch.autograd.grad((f(x) * w).sum(), x, create_graph=True)[0]
                second = torch.autograd.grad((linear * u).sum(), x, retain_graph=True)[
                    0
                ]
                torch.testing.assert_close(
                    (v * w).sum(), (linear * u).sum(), atol=2e-4, rtol=2e-3
                )
                torch.testing.assert_close(
                    (h * w).sum(), (second * u).sum(), atol=2e-4, rtol=2e-3
                )
                earlier = torch.zeros_like(x)
                earlier[:, 5] = u[:, 5]
                now = torch.zeros_like(x)
                now[:, 7] = u[:, 7]
                first, cross = token_pair(f, x, now[:, 7], earlier[:, 5], 7, 2)
                grad = torch.autograd.grad(
                    (f(x)[:, 7] * w[:, 7]).sum(), x, create_graph=True
                )[0]
                crossgrad = torch.autograd.grad((grad * earlier).sum(), x)[0]
                torch.testing.assert_close(
                    (first * w[:, 7]).sum(),
                    (grad * earlier).sum(),
                    atol=2e-4,
                    rtol=2e-3,
                )
                torch.testing.assert_close(
                    (cross * w[:, 7]).sum(),
                    (crossgrad * now).sum(),
                    atol=2e-4,
                    rtol=2e-3,
                )
    print("independent directional and cross-token checks passed", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("preflight", "pilot", "extend"))
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.stage == "preflight":
        test_second_derivatives()
        with torch.no_grad():
            for l in (0, 2, 30):
                calc_point(l, 0, True)
    else:
        shard = int(os.environ["SLURM_ARRAY_TASK_ID"])
        jobs = (
            [(shard, 0)]
            if args.stage == "pilot"
            else [(l, i) for i in range(1, 16) for l in LAYERS][shard::16]
        )
        with torch.no_grad():
            for layer, point in jobs:
                calc_point(layer, point)
