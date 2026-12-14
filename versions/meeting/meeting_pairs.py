"""Profile every same-block head to gated-MLP-neuron connection and intervene on selected pairs."""

import argparse
from contextlib import ExitStack
import hashlib
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from depth_common import ROOT
from depth_collect import MODEL as QWEN, REV
from component_score import load
from hlens.device import gpu_transfer, staged_dispatch
from h_prepare import pinned_revision
from meeting_olmo import items_for, open_model
from workspace_lens import get_hf_model


def heads(block):
    if getattr(block, "block_type", None) == "linear_attention":
        return block.linear_attn.out_proj, block.linear_attn.head_v_dim, "delta_value"
    return block.self_attn.o_proj, block.self_attn.head_dim, "attention"


def trace(model, prefix):
    fields = {k: [] for k in ("x", "o", "z", "h")}

    def record_x(m, a, kw):
        x = a[0] if a else kw["hidden_states"]
        fields["x"].append(x[0, -1].detach())

    def record_o(m, a):
        fields["o"].append(a[0][0, -1].detach())

    def record_z(m, a):
        fields["z"].append(a[0])

    def record_h(m, a, res):
        fields["h"].append(res[0] if isinstance(res, tuple) else res)

    with ExitStack() as stack:

        def enable(m, a, out):
            return out.requires_grad_(True)

        stack.callback(model._embed_tokens.register_forward_hook(enable).remove)
        for block in model.layers:
            stack.callback(
                block.register_forward_pre_hook(record_x, with_kwargs=True).remove
            )
            stack.callback(heads(block)[0].register_forward_pre_hook(record_o).remove)
            stack.callback(
                block.mlp.down_proj.register_forward_pre_hook(record_z).remove
            )
            stack.callback(block.register_forward_hook(record_h).remove)
        end = model.forward(
            torch.tensor([prefix], device=model.input_device)
        ).last_hidden_state
        logits = model._lm_head(
            gpu_transfer(end[:, -1], model._lm_head.weight.device)
        ).float()
        y = int(logits.argmax())
        logp = logits.log_softmax(-1)[0, y]
    n = len(model.layers)
    grad = torch.autograd.grad(logp, fields["z"] + fields["h"])
    return (
        fields["x"],
        fields["o"],
        [v[0, -1].detach() for v in fields["z"]],
        [v[0, -1].detach() for v in fields["h"]],
        [v[0, -1].detach() for v in grad[:n]],
        [v[0, -1].detach() for v in grad[n:]],
        y,
        float(logp.detach()),
    )


def after_heads(block, x, o):
    projection, _, _ = heads(block)
    a = projection(o)
    if hasattr(block, "post_feedforward_layernorm"):
        residual = x + block.post_attention_layernorm(a)
        return residual, residual
    residual = x + a
    return residual, block.post_attention_layernorm(residual)


def finish(block, residual, z):
    out = block.mlp.down_proj(z)
    if hasattr(block, "post_feedforward_layernorm"):
        out = block.post_feedforward_layernorm(out)
    return residual + out


def counterfactuals(block, x, o, z_clean, h_clean, gz):
    projection, width, _ = heads(block)
    # A block pre-hook may observe the previous shard before Accelerate moves the input.
    device = projection.weight.device
    x, o, z_clean, h_clean, gz = (
        gpu_transfer(v, device) for v in (x, o, z_clean, h_clean, gz)
    )
    n = o.numel() // width
    # Row zero is clean; each remaining row zeros exactly one projection input head.
    masked = o.repeat(n + 1, 1)
    idx = torch.arange(n, device=o.device)
    masked[1:].view(n, n, width)[idx, idx] = 0
    r, m = after_heads(block, x, masked)
    z = block.mlp.act_fn(block.mlp.gate_proj(m)) * block.mlp.up_proj(m)
    edge = (z[:1].float() - z[1:].float()) * gz.float()
    j, k = divmod(int(edge.abs().reshape(-1).argmax()), z.shape[1])
    # Recompute the clean and head-only local blocks with the same batch kernels.
    sample = torch.tensor([0, j + 1, 0, j + 1], device=o.device)
    zs = z[sample]
    zs[2:, k] = 0
    hs = finish(block, r[sample], zs)
    hc, hoff, noff, both = hs.float()
    # A locally silent chip/unit gives a flat screen; selection is deterministic.
    hcos = float(F.cosine_similarity(hc[None], h_clean[None].float()))
    zcos = float(F.cosine_similarity(z[:1].float(), z_clean[None].float()))
    if hcos < 0.99 or (z_clean.float().norm() > 0 and zcos < 0.99):
        raise ValueError(f"clean block replay failed: {hcos=}, {zcos=}")
    # Control neuron of nearest absolute clean activation, with deterministic ties.
    distance = (z[0].abs().float() - z[0, k].abs().float()).abs()
    distance[k] = float("inf")
    control = int(distance.argmin())
    return (
        torch.stack((hc - hoff, hc - noff, hc - both)).to(z.dtype).cpu(),
        (
            j,
            k,
            control,
            float(edge[j, k]),
            float(edge[j, control]),
            hcos,
            zcos,
            n,
            z.shape[1],
        ),
    )


def interventions(model, prefix, l, j, k, control, y, clean_logp):
    block = model.layers[l]
    projection, width, _ = heads(block)

    # (head, neuron) gates in row order clean, head off, neuron off, both off,
    # control-neuron off, head and control-neuron off.
    def mask_heads(module, args):
        q = args[0].clone()
        q[[1, 3, 5], -1, j * width : (j + 1) * width] = 0
        return (q, *args[1:])

    def mask_neurons(module, args):
        q = args[0].clone()
        q[[2, 3], -1, k] = 0
        q[[4, 5], -1, control] = 0
        return (q, *args[1:])

    with ExitStack() as hooks:
        hooks.callback(projection.register_forward_pre_hook(mask_heads).remove)
        hooks.callback(
            block.mlp.down_proj.register_forward_pre_hook(mask_neurons).remove
        )
        ids = (
            torch.tensor([prefix], device=model.input_device).expand(6, -1).contiguous()
        )
        end = model.forward(ids).last_hidden_state
        logits = model._lm_head(
            gpu_transfer(end[:, -1], model._lm_head.weight.device)
        ).float()
        values = logits.log_softmax(-1)[:, y]
    if not torch.isfinite(values).all():
        raise FloatingPointError("nonfinite intervention output")
    return values.cpu().tolist(), float(abs(values[0] - clean_logp))


def scheduled_layers(entries, n):
    # Interleave tasks, deterministic hash order within each. Every block gets trials.
    from collections import defaultdict

    by_task = defaultdict(list)
    for i, (t, key, _, _) in enumerate(entries):
        by_task[t].append((hashlib.sha256((t + "/" + key).encode()).hexdigest(), i))
    buckets = [sorted(v) for _, v in sorted(by_task.items())]
    ordered = [
        bucket[i][1]
        for i in range(max(map(len, buckets)))
        for bucket in buckets
        if i < len(bucket)
    ]
    order = np.random.default_rng(112).permutation(n)
    schedule = {i: int(order[k % n]) for k, i in enumerate(ordered)}
    assert len(set(schedule.values())) == n
    return schedule


def run(kind):
    dest = ROOT / ("artifacts/meeting-pairs-" + kind + "-v1")
    dest.mkdir(exist_ok=True, parents=True)
    if kind == "olmo":
        model = open_model()
        entries, _ = items_for(model)
    else:
        if torch.cuda.device_count() == 3:
            budgets = {0: "18GiB", 1: "18GiB", 2: "20GiB", "cpu": "12GiB"}
        else:
            budgets = {0: "29GiB", 1: "32GiB", "cpu": "12GiB"}
        model = get_hf_model(
            QWEN,
            revision=REV,
            device_map="auto",
            attn_implementation="sdpa",
            max_memory=budgets,
        )
        assert pinned_revision(QWEN, model) == REV
        assert all(
            str(d) not in {"cpu", "disk"}
            for d in model._hf_model.hf_device_map.values()
        )
        entries = []
        for f in sorted((ROOT / "artifacts/component-readouts-v1").glob("eval-*.pt")):
            d = load(f)
            entries.extend(
                (t, key, p, lab)
                for (t, key), p, lab in zip(
                    d["keys"], d["prefixes"], d["labels"], strict=True
                )
            )
        assert len(entries) == 329
    model._hf_model.eval().requires_grad_(False)
    schedule = scheduled_layers(entries, len(model.layers))
    for i, (task, key, prefix, labels) in enumerate(entries):
        path = dest / f"item-{i:03d}.pt"
        if path.is_file():
            continue
        x, o, z, h, gz, gh, y, logp = trace(model, prefix)
        with torch.no_grad():
            deltas, metrics = [], []
            for l, block in enumerate(model.layers):
                diff, selected = counterfactuals(block, x[l], o[l], z[l], h[l], gz[l])
                deltas.append(diff)
                metrics.append(selected)
            l = schedule[i]
            j, k, control = metrics[l][:3]
            effects, drift = interventions(model, prefix, l, j, k, control, y, logp)
            record = dict(
                task=task,
                item=key,
                labels=labels,
                prefix=prefix,
                y=y,
                logp=logp,
                layer_types=[heads(b)[2] for b in model.layers],
                tested_layer=l,
                effects=effects,
                clean_batch_logp_drift=drift,
                metrics=metrics,
                delta=torch.stack(deltas),
                g=torch.stack([v.float().cpu() for v in gh]),
                h=torch.stack([v.cpu() for v in h]),
            )
        tmp = path.with_suffix(".tmp")
        torch.save(record, tmp)
        tmp.replace(path)
        if i % 10 == 0:
            print("saved pair study", kind, i + 1, len(entries), flush=True)
    (dest / "done").touch()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=("qwen", "olmo"))
    with staged_dispatch():
        run(p.parse_args().kind)
