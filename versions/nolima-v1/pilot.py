"""One prefill and cached step per prompt. No label is used to choose readouts."""

import hashlib, json, os, re, sys, time
from pathlib import Path
from contextlib import nullcontext
import torch
import numpy as np
from experiment import Run, Capture, staged_dispatch, sample, ROOT, STORE, save, commit
from reader import rms
from hlens.device import gpu_transfer
from jpp_eval import native_logits
from lens_evals.eval_utils import candidate_token_ids

HERE = Path(__file__).resolve().parent
OUT = ROOT / "results" / HERE.name
BUDGETS = (1000, 2000, 3000)


def digest():
    return hashlib.sha256(
        b"".join(
            p.read_bytes()
            for p in (
                Path(__file__),
                HERE / "cases.json",
                ROOT / "live-kv-v1/reader.py",
                ROOT / "live-kv-v1/experiment.py",
                ROOT / "qwen-sweep-v3/jpp_eval.py",
            )
        )
    ).hexdigest()


def inputs(run, c):
    tok = run.model.tokenizer
    prompt = tok.apply_chat_template(
        [dict(role="user", content=c["text"])],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    assert c["text"] in prompt
    ids = tok(prompt, add_special_tokens=False).input_ids
    assert 900 <= len(ids) <= 1250
    forms = []
    for w in (c["target"], c["decoy"]):
        form = candidate_token_ids(tok, w)
        assert form == c["forms"][run.kind][w] and form and set(form).isdisjoint(ids), (
            w,
            form,
        )
        assert not re.search(r"(?<!\w)" + re.escape(w) + r"(?!\w)", prompt, re.I)
        forms.append(torch.tensor(form, device=run.device))
    return torch.tensor([ids], device=run.model.input_device), forms


def ranks(run, vec, forms):
    """One vocab projection per row. Strictly greater logits outrank an accepted form."""
    result = []
    for chunk in vec.split(256):
        scores = native_logits(run.model, chunk, run.mask)
        values = []
        for form in forms:
            best = scores.index_select(1, form).amax(1, keepdim=True)
            rank = 1 + (scores > best).sum(1, dtype=torch.int32)
            values.append(torch.where(torch.isfinite(best[:, 0]), rank, -1))
        result.append(torch.stack(values, 1))
        del scores
    return torch.cat(result)


def answer(run, output):
    tok = run.model.tokenizer
    tokens = []
    for step in range(12):
        token = int(output.logits[0, -1].argmax())
        if token in tok.all_special_ids:
            break
        tokens.append(token)
        if step < 11:
            output = run.forward(
                torch.tensor([[token]], device=run.model.input_device),
                output.past_key_values,
            )
    return tok.decode(tokens, skip_special_tokens=True).strip()


def run_one(run, c, sign):
    i = c["index"]
    ids, forms = inputs(run, c)
    T = ids.size(1)
    coord = sample(run.n, run.blocks, T, i, budget=BUDGETS[-1] + 7)
    assert coord.shape == (3000, 3) and len(np.unique(coord, axis=0)) == 3000
    assert np.all((coord[:, 2] >= 1) & (coord[:, 2] < T))
    layers = list(range(run.n))
    with Capture(run.model, layers, [], whole=True).hooks() as before:
        cache = run.forward(ids[:, :-1]).past_key_values
    with Capture(run.model, layers, run.blocks).hooks() as live:
        output = run.forward(ids[:, -1:], cache)
    assert torch.isfinite(output.logits).all() and output.logits.float().std() > 1e-4
    # Reuse full-prefix baseline scores across the four arms. Only the seven
    # original blocks are retained for the separate goal-guided experiment.
    all_ranks = []
    current = []
    beam_blocks = []
    for l in layers:
        h = gpu_transfer(
            torch.cat([before.states.pop(l), live.states.pop(l)], dim=0), run.device
        )
        assert h.shape == (T, run.dim) and h.dtype == torch.bfloat16
        if l in run.anchors:
            beam_blocks.append(h.cpu())
        z = h.float() @ run.maps[l].T
        current.append(z[-1].clone())
        all_ranks.append(ranks(run, z, forms))
    base = torch.stack(all_ranks).cpu().numpy()
    assert base.shape == (run.n, T, 2) and base.min() > 0
    left = rms(torch.stack(current))
    # Each (layer, prior position) is evaluated only once. Current token index
    # is T-1, so lag 1 refers to T-2. Current key remains in the denominator.
    right = torch.empty((len(coord), run.dim), device=run.device)
    for j in run.blocks:
        slots = np.flatnonzero(coord[:, 1] == j)
        if not len(slots):
            continue
        p, rev = np.unique(T - 1 - coord[slots, 2], return_inverse=True)
        assert 0 <= p.min() and p.max() < T - 1
        w = gpu_transfer(live.writes(j, p, T), run.device).float()
        if i == 0:
            check = gpu_transfer(live.writes(j, np.arange(T), T), run.device).float()[
                p.tolist()
            ]
            assert torch.nn.functional.cosine_similarity(check, w).mean() > 0.999
        mapped = rms(w @ run.maps[j].T)
        right[torch.as_tensor(slots, device=run.device)] = mapped.index_select(
            0, torch.as_tensor(rev.ravel(), device=run.device)
        )
    assert torch.isfinite(right).all() and torch.all(right.norm(dim=1) > 0)
    pairs = (
        left.index_select(0, torch.as_tensor(coord[:, 0], device=run.device)) + right
    ) * 0.5
    pair_ranks = ranks(run, pairs, forms).cpu().numpy()
    assert pair_ranks.min() > 0
    # Answer decoding happens only after recording the search. Never feed the
    # intermediate, answer or any generated token into a scored readout.
    response = answer(run, output)
    methods = {
        "seven_current": base[run.anchors, -1],
        "all_current": base[:, -1],
        "seven_prefix": base[run.anchors],
        "all_prefix": base,
    }
    methods.update({f"prefix_{b}": pair_ranks[:b] for b in BUDGETS})
    scores = {k: v.reshape(-1, 2).min(0).tolist() for k, v in methods.items()}
    blocks = STORE / HERE.name / run.kind / f"{i:03d}.pt"
    blocks.parent.mkdir(exist_ok=True, parents=True)
    tmp = blocks.with_suffix(".tmp")
    torch.save(
        dict(blocks=torch.stack(beam_blocks), index=i, sign=sign, layers=run.anchors),
        tmp,
    )
    tmp.replace(blocks)
    dest = OUT / run.kind
    commit(
        dest / "ranks" / f"{i:03d}.npz",
        ids=ids[0].cpu().numpy(),
        single=base,
        pair=pair_ranks,
        coords=coord.astype(np.int16),
        anchors=run.anchors,
        sign=sign,
    )
    record = dict(
        index=i,
        model=run.kind,
        target=c["target"],
        decoy=c["decoy"],
        length=T,
        sign=sign,
        answer=c["answer"],
        response=response,
        correct=bool(
            re.search(r"(?<!\w)" + re.escape(c["answer"]) + r"(?!\w)", response, re.I)
        ),
        scores=scores,
        counts={k: v.size // 2 for k, v in methods.items()},
    )
    save(dest / "scores" / f"{i:03d}.json", record)
    print("DONE", i, T, record["correct"], scores, flush=True)


@torch.inference_mode()
def main(kind):
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    cases = json.loads((HERE / "cases.json").read_text())
    assert len(cases) == 100
    sign = digest()
    run = Run(kind)
    print("PREFLIGHT", sign, flush=True)
    for c in cases:
        inputs(run, c)
    with staged_dispatch() if kind == "qwen" else nullcontext():
        for i, c in enumerate(cases):
            assert i == c["index"]
            path = OUT / kind / "scores" / f"{i:03d}.json"
            if path.exists():
                assert json.loads(path.read_text())["sign"] == sign
                continue
            run_one(run, c, sign)
    print("COMPLETE", kind, flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
