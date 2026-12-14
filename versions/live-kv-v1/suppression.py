"""Directed modulation: score only the copied sentence, before and after ablation."""

import json
from contextlib import ExitStack, contextmanager
from functools import partial
import numpy as np
import torch
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from lens_evals.eval_utils import candidate_token_ids
from reader import Capture, rms, SEED
from hlens.device import gpu_transfer
from interventions import TASKS, directions, ARMS
from jpp_eval import native_logits, target_ranks

dataset = json.loads((TASKS / "directed-modulation.json").read_text())
cases = [
    (topic, text)
    for topic in dataset["topic_categories"]
    for text in dataset["carrier_sentences"]
]
phrases = {p["name"]: p["text"] for p in dataset["phrasings"]}
instructions = {
    "focus": phrases["foc_think"],
    "suppress": phrases["neg_dont"],
    "neutral": phrases["men_natural"],
    "none": "",
}


def prompt(tok, topic, carrier, template):
    prefix = (
        template.format(x=topic)
        + "\nCopy this sentence exactly: "
        + carrier
        + "\nCopy:\n"
    )
    enc = tok(prefix + carrier, return_offsets_mapping=True)
    positions = [
        j for j, (a, b) in enumerate(enc.offset_mapping) if a >= len(prefix) and b > a
    ]
    assert positions == list(range(positions[0], len(enc.input_ids)))
    assert all(b <= len(prefix) or a >= len(prefix) for a, b in enc.offset_mapping)
    return enc.input_ids, positions[0]


def design(run, n, i):
    # Every pair uses only information available by that readout depth and token.
    # Give every copied position a conventional singleton at each of the seven depths.
    base = [(l, t, -1, -1) for l in run.anchors for t in range(n)]
    pairs = [
        (l, t, b, s)
        for l in run.anchors
        for b in run.blocks
        if b <= l
        for t in range(1, n)
        for s in range(t)
    ]
    order = np.random.default_rng(SEED + i).permutation(len(pairs))
    assert len(base) < 1000 and len(base) + len(pairs) >= 1000
    return np.asarray(base + [pairs[j] for j in order[: 1000 - len(base)]])


def remove(axes, mod, args, out):
    x = out.float()
    return (x - (x @ axes) @ axes.T).to(out.dtype)


@contextmanager
def trace(run, depths, ablation):
    # Observe all teacher-forced response queries in parallel with a causal mask.
    model = run.model
    record = Capture(model, run.anchors, [], whole=True)

    def gate(l, d, module, args, y):
        record.gates[l] = y[0].view(y.shape[1], -1, 2 * d)[:, :, d:].sigmoid()

    def raw(l, module, args):
        record.raw[l] = args[0][0]

    original = ALL_ATTENTION_FUNCTIONS["sdpa"]

    def observe(module, q, k, v, *args, **kwargs):
        if module.layer_idx in depths:
            record.qkv[module.layer_idx] = (q[0], k[0], v[0])
        return original(module, q, k, v, *args, **kwargs)

    with ExitStack() as stack:
        for l, axes in ablation.items():
            handle = model.layers[l].register_forward_hook(partial(remove, axes))
            stack.callback(handle.remove)
        stack.enter_context(record.hooks())
        ALL_ATTENTION_FUNCTIONS["sdpa"] = observe
        stack.callback(ALL_ATTENTION_FUNCTIONS.__setitem__, "sdpa", original)
        for l in depths:
            block = model.layers[l]
            a = block.self_attn
            if run.kind == "qwen":
                handle = a.q_proj.register_forward_hook(partial(gate, l, a.head_dim))
            else:
                handle = block.post_attention_layernorm.register_forward_pre_hook(
                    partial(raw, l)
                )
            stack.callback(handle.remove)
        yield record


def extract(run, encoded, start, plan, ablation):
    depths = sorted(set(plan[:, 2].tolist()) - {-1})
    ids = torch.tensor([encoded], device=run.model.input_device)
    with trace(run, depths, ablation) as cap:
        run.forward(ids)
    n = len(encoded) - start
    rows = {}
    for l in run.anchors:
        rows[l] = gpu_transfer(cap.states[l][start:], run.device).float()
    refs = {}
    for l in depths:
        block = run.model.layers[l]
        a = block.self_attn
        indices = np.unique(plan[plan[:, 2] == l][:, [1, 3]], axis=0)
        q, k, v = cap.qkv[l]
        assert k.size(1) == len(encoded) and (
            not getattr(a, "sliding_window", None) or len(encoded) <= a.sliding_window
        )
        t, s = torch.as_tensor(indices, device=k.device).T
        scores = (
            q[:, start:]
            @ k.repeat_interleave(a.num_key_value_groups, 0).transpose(1, 2)
        ) * a.scaling
        mask = torch.ones((n, len(encoded)), device=q.device, dtype=torch.bool).triu(
            start + 1
        )
        weights = (
            scores.float()
            .masked_fill(mask, -torch.inf)
            .softmax(-1)[:, t, start + s]
            .T.to(v.dtype)
        )
        value = (
            v[:, start + s].transpose(0, 1).repeat_interleave(a.num_key_value_groups, 1)
        )
        if run.kind == "qwen":
            value = value * cap.gates[l][start + t]
        w = a.o_proj((value * weights[:, :, None]).flatten(1))
        if run.kind == "olmo":
            norm = block.post_attention_layernorm
            denom = (
                cap.raw[l][start + t].float().square().mean(1, keepdim=True)
                + norm.variance_epsilon
            ).rsqrt()
            w = (w.float() * denom * norm.weight.float()).bfloat16()
        w = gpu_transfer(w, run.device).float()
        offset = n if l in rows else 0
        rows[l] = torch.cat([rows[l], w]) if offset else w
        for j, (p, source) in enumerate(indices):
            refs[l, p, source] = offset + j
    return rows, refs


def scores(run, bank, plan, arm, forms):
    rows, refs = bank
    offset = {}
    parts = []
    count = 0
    for l, x in rows.items():
        offset[l] = count
        parts.append(x @ run.maps[l].T if arm == "jpp" else x)
        count += len(x)
    z = torch.cat(parts)
    left = [offset[l] + p for l, p, b, s in plan]
    right = [offset[b] + refs[b, p, s] for l, p, b, s in plan if b >= 0]
    single = len(left) - len(right)
    norm = rms(z)
    vectors = torch.cat([z[left[:single]], 0.5 * (norm[left[single:]] + norm[right])])
    ranks = (
        torch.cat(
            [
                target_ranks(native_logits(run.model, x, run.mask), forms)
                for x in vectors.split(192)
            ]
        )
        .cpu()
        .numpy()
    )
    return ranks.tolist()


def measure(run, i, case):
    category, carrier = case
    tok = run.model.tokenizer
    forms = sorted(
        {v for word in category["members"] for v in candidate_token_ids(tok, word)}
        - set(run.mask.tolist())
    )
    assert forms
    band = list(range(16, 29)) if run.kind == "qwen" else list(range(8, 15))
    # Zero the span of the accepted directions jointly. Discard numerical dependencies.
    bases = {}
    for arm in ARMS:
        bases[arm] = {}
        for l in band:
            A = directions(run, arm, l, forms)
            U, S, _ = torch.linalg.svd(A, full_matrices=False)
            keep = S > S.max() * max(A.shape) * torch.finfo(A.dtype).eps
            bases[arm][l] = gpu_transfer(
                U[:, keep].contiguous(), next(run.model.layers[l].parameters()).device
            )
    result = dict(
        index=i,
        category=category["name"],
        carrier=carrier,
        forms=forms,
        band=band,
        rows=[],
    )
    response = None
    for condition, template in instructions.items():
        encoded, start = prompt(tok, category["name"], carrier, template)
        if response is None:
            response = encoded[start:]
            plan = design(run, len(response), i)
            result.update(
                plan=plan.tolist(),
                response=response,
                overlap=bool(set(response) & set(forms)),
            )
        assert response == encoded[start:]
        clean = extract(run, encoded, start, plan, {})
        for arm in ARMS:
            record = dict(
                condition=condition,
                arm=arm,
                start=start,
                ids=encoded,
                ranks=scores(run, clean, plan, arm, forms),
            )
            if condition in ("focus", "suppress"):
                edited = extract(run, encoded, start, plan, bases[arm])
                record["ablated"] = scores(run, edited, plan, arm, forms)
            result["rows"].append(record)
    return result
