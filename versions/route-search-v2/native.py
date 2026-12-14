"""Replay pinned native attention on saved block inputs without a language-model pass.
The per-source writes sum to attention's residual contribution, within BF16 error.
No benchmark labels or target vocabulary scores enter this stage.
"""

import json, sys, time
import torch
from torch.nn import functional as F
from safetensors import safe_open
from transformers import AutoConfig
from source_data import ROOT, REV, raw, save_pt, cache, FIT, COUNT, OUT, commit


def build(m):
    qwen = m == "qwen"
    key = "Qwen--Qwen3.6-27B" if qwen else "allenai--Olmo-3-7B-Instruct"
    base = ROOT / "hf" / "hub" / ("models--" + key) / "snapshots" / REV[m]
    cfg = AutoConfig.from_pretrained(str(base), local_files_only=True)
    if qwen:
        from transformers.models.qwen3_5.modeling_qwen3_5 import (
            Qwen3_5Attention as Attn,
            Qwen3_5TextRotaryEmbedding as Rot,
            Qwen3_5RMSNorm as Norm,
            apply_rotary_pos_emb,
        )

        cfg = cfg.text_config
    else:
        from transformers.models.olmo3.modeling_olmo3 import (
            Olmo3Attention as Attn,
            Olmo3RotaryEmbedding as Rot,
            Olmo3RMSNorm as Norm,
            apply_rotary_pos_emb,
        )
    cfg._attn_implementation = "eager"
    idx = json.loads((base / "model.safetensors.index.json").read_text())["weight_map"]

    def read(k):
        with safe_open(str(base / idx[k]), framework="pt", device="cpu") as f:
            return f.get_tensor(k).to("cuda", torch.bfloat16)

    rot = Rot(config=cfg).cuda()
    blocks = {}
    for l, t in enumerate(cfg.layer_types):
        # Activation l-1 is the input of block l. There is no embedding in the archive.
        if l == 0 or t == "linear_attention":
            continue
        p = ("model.language_model.layers." if qwen else "model.layers.") + str(l) + "."
        with torch.device("meta"):
            a = Attn(cfg, l)
            norm = Norm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        a.load_state_dict(
            {k: read(p + "self_attn." + k) for k in a.state_dict()}, assign=True
        )
        norm.load_state_dict(
            {
                "weight": read(
                    p
                    + ("input_layernorm." if qwen else "post_attention_layernorm.")
                    + "weight"
                )
            },
            assign=True,
        )
        blocks[l] = (t, a.eval(), norm.eval())
    return qwen, rot, blocks, apply_rotary_pos_emb


def capture(x, modules, audit):
    qwen, rot, blocks, rotate = modules
    L, T, D = x.shape
    pos = torch.arange(T, device=x.device)[None, :]
    mask = torch.full((1, 1, T, T), -torch.inf, device=x.device, dtype=x.dtype).triu(1)
    angles = {}
    records = []
    checks = []
    for l, (kind, a, norm) in blocks.items():
        assert (
            T <= getattr(a, "sliding_window", None)
            if getattr(a, "sliding_window", None)
            else True
        )
        inp = x[l - 1][None]
        h = norm(inp) if qwen else inp
        if kind not in angles:
            angles[kind] = rot(h, pos) if qwen else rot(h, pos, kind)
        d = a.head_dim
        if qwen:
            q, g = a.q_proj(h).view(1, T, -1, 2 * d).chunk(2, -1)
            q = a.q_norm(q)
            k = a.k_norm(a.k_proj(h).view(1, T, -1, d))
            gate = g[0, -1].sigmoid()
        else:
            q = a.q_norm(a.q_proj(h)).view(1, T, -1, d)
            k = a.k_norm(a.k_proj(h)).view(1, T, -1, d)
            gate = 1.0
        q, k = rotate(q.transpose(1, 2), k.transpose(1, 2), *angles[kind])
        v = a.v_proj(h).view(T, -1, d).repeat_interleave(a.num_key_value_groups, dim=1)
        k = k.repeat_interleave(a.num_key_value_groups, dim=1)
        score = (q @ k.transpose(-1, -2)) * a.scaling
        prob = (score + mask).float().softmax(-1)[0]
        # The reverse edge is an offline score before masking, never a causal probability.
        reverse = score[0, :, :, -1].float()
        gated = v * gate
        pieces = a.o_proj(
            (gated * prob[:, -1].T[:, :, None].to(v.dtype)).reshape(T, -1)
        )
        if audit:
            ref, att = a(h, position_embeddings=angles[kind], attention_mask=mask)
            torch.testing.assert_close(prob.bfloat16(), att[0], atol=1e-5, rtol=1e-4)
            original = ref[0, -1] if qwen else norm(ref[0, -1])
        if not qwen:
            # The output RMS denominator is shared by every source at the current token.
            denom = (
                pieces.float().sum(0).square().mean() + a.config.rms_norm_eps
            ).rsqrt()
            pieces = (pieces.float() * denom * norm.weight.float()).bfloat16()
        if audit:
            checks.append(
                F.cosine_similarity(original.float(), pieces.float().sum(0), dim=0)
            )
        records.append(
            (prob.mean(0), prob[:, -1], reverse, gated.float().norm(dim=-1).T, pieces)
        )
    rec = {
        k: torch.stack(r)
        for k, r in zip(("graph", "last", "reverse", "vnorm", "write"), zip(*records))
    }
    assert all(torch.isfinite(v).all() for v in rec.values())
    if audit:
        rec["min_cosine"] = float(torch.stack(checks).min().detach())
        assert rec["min_cosine"] > 0.99, rec["min_cosine"]
    rec["layers"] = list(blocks)
    return rec


@torch.inference_mode()
def main(m):
    print(m, torch.cuda.get_device_name(), flush=True)
    modules = build(m)
    print("Attention blocks", list(modules[2]), flush=True)
    start = time.time()
    audit = []
    for fit in (True, False):
        for i in range(FIT[m] if fit else COUNT[m]):
            path = cache(m, fit, i)
            if path.is_file():
                if i % 50 == 0:
                    audit.append(
                        torch.load(path, map_location="cpu", weights_only=True)[
                            "min_cosine"
                        ]
                    )
                continue
            x, r = raw(m, fit, i)
            rec = capture(x.to("cuda", torch.bfloat16), modules, i % 50 == 0)
            rec = {k: v.cpu() if torch.is_tensor(v) else v for k, v in rec.items()}
            if "min_cosine" in rec:
                audit.append(rec["min_cosine"])
            save_pt(path, dict(**rec, ids=r["ids"], revision=REV[m]))
            if i % 25 == 0:
                print(
                    "fit" if fit else "test",
                    i,
                    "elapsed",
                    round(time.time() - start, 1),
                    "min cosine",
                    min(audit),
                    flush=True,
                )
    report = dict(
        layers=list(modules[2]),
        revision=REV[m],
        audit_min_cosines=audit,
        fit=FIT[m],
        test=COUNT[m],
        peak_GB=torch.cuda.max_memory_allocated() / 1e9,
    )
    commit(OUT / m / "native-audit.json", report)
    print("DONE", report, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
