"""Collect a clean state and its greedy-answer log-probability gradient at each read site."""

from contextlib import ExitStack
import torch
import torch.nn.functional as F
from depth_common import ROOT
from depth_collect import MODEL, REV
from h_prepare import pinned_revision
from hlens.device import gpu_transfer, staged_dispatch
from workspace_lens import get_hf_model

SRC = ROOT / "artifacts/component-readouts-v1"
DEST = ROOT / "artifacts/meeting-lens-v1"


def collect_batch(model, prefixes):
    lengths = [len(ids) for ids in prefixes]
    tokens = torch.zeros((len(prefixes), max(lengths)), dtype=torch.long)
    for i, ids in enumerate(prefixes):
        tokens[i, : len(ids)] = torch.as_tensor(ids)
    states = []

    def capture(module, args, result):
        h = result[0] if isinstance(result, tuple) else result
        if not states:
            h.requires_grad_(True)
        states.append(h)

    # Only causal prefix tokens are read. Padding lies strictly after the scored position.
    with ExitStack() as stack:
        for block in model.layers[:-1]:
            stack.callback(block.register_forward_hook(capture).remove)
        output = model.forward(tokens.to(model.input_device))
    assert len(states) == len(model.layers) - 1
    end = output.last_hidden_state

    def at_read(x):
        return x[
            torch.arange(len(lengths), device=x.device),
            torch.tensor(lengths, device=x.device) - 1,
        ]

    logits = model._lm_head(
        gpu_transfer(at_read(end), model._lm_head.weight.device)
    ).float()
    y = logits.detach().argmax(-1)
    logp = logits.log_softmax(-1).gather(1, y[:, None]).squeeze(1)
    grads = torch.autograd.grad(logp.sum(), states)
    h = torch.stack([at_read(v.detach()).cpu() for v in states])
    g = torch.stack([at_read(v.detach()).float().cpu() for v in grads])
    if not (
        torch.isfinite(h).all()
        and torch.isfinite(g).all()
        and torch.isfinite(logp).all()
    ):
        raise FloatingPointError(
            "nonfinite activation, gradient, or answer log probability"
        )
    return h, g, y.cpu(), logp.detach().cpu()


def batches(model, chunk):
    prefixes = chunk["prefixes"]
    order = sorted(range(len(prefixes)), key=lambda i: len(prefixes[i]))
    hs, gs, ys, ps = [], [], [], []

    def record(indices):
        try:
            result = collect_batch(model, [prefixes[i] for i in indices])
        except torch.OutOfMemoryError:
            if len(indices) == 1:
                raise
        else:
            for values, x in zip((hs, gs, ys, ps), result, strict=True):
                values.append(x)
            return
        torch.cuda.empty_cache()
        middle = len(indices) // 2
        record(indices[:middle])
        record(indices[middle:])

    for i in range(0, len(order), 4):
        record(order[i : i + 4])
    restore = torch.tensor(order).argsort()
    h = torch.cat(hs, dim=1)[:, restore]
    g = torch.cat(gs, dim=1)[:, restore]
    y, p = (torch.cat(v)[restore] for v in (ys, ps))
    cos = F.cosine_similarity(h.float(), chunk["components"][-1].float(), dim=-1)
    if cos.min() < 0.99:
        raise ValueError(
            f"source state replay differs: minimum cosine {cos.min().item()}"
        )
    return dict(
        h=h,
        g=g,
        greedy=y,
        logp=p,
        keys=chunk["keys"],
        greedy_agreement=int((y == torch.tensor(chunk["next_ids"])).sum()),
        min_cos=float(cos.min()),
    )


def main():
    assert (SRC / "done").is_file()
    DEST.mkdir(exist_ok=True, parents=True)
    n_gpu = torch.cuda.device_count()
    if n_gpu == 3:
        budgets = {0: "18GiB", 1: "18GiB", 2: "20GiB", "cpu": "12GiB"}
    elif n_gpu == 2:
        budgets = {0: "29GiB", 1: "32GiB", "cpu": "12GiB"}
    else:
        raise ValueError(f"expected a two- or three-GPU allocation, got {n_gpu}")
    model = get_hf_model(
        MODEL,
        revision=REV,
        attn_implementation="sdpa",
        device_map="auto",
        max_memory=budgets,
    )
    assert pinned_revision(MODEL, model) == REV
    assert len(model.layers) == 64 and model._logit_softcap is None
    assert all(
        str(d) not in {"cpu", "disk"} for d in model._hf_model.hf_device_map.values()
    )
    model._hf_model.eval().requires_grad_(False)
    # The rule is fixed and uses no fit labels. Score only the held-out cohort.
    files = sorted(SRC.glob("eval-*.pt"))
    assert len(files) == 14
    for path in files:
        dest = DEST / path.name
        if dest.exists():
            continue
        chunk = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        result = batches(model, chunk)
        tmp = dest.with_suffix(".tmp")
        torch.save(result, tmp)
        tmp.replace(dest)
        print(
            f"{path.name} items={len(result['keys'])} min_cos={result['min_cos']:.5f} greedy_agreement={result['greedy_agreement']}",
            flush=True,
        )
    (DEST / "done").touch()


if __name__ == "__main__":
    with staged_dispatch():
        main()
