"""Compare full-prefix prefill with decoding the same final prefix token from a fresh cache."""

from contextlib import nullcontext
import json
import os
import statistics
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parents[1]
REV = "1cda14dd71a3f47115850eb790f416f165da1cb5"
folder = ROOT / "hf/hub/models--Qwen--Qwen3.6-27B/snapshots" / REV
cases = json.loads((ROOT / "qwen-sweep-v3/qwen.json").read_text())
devices = torch.cuda.device_count()
assert devices in (1, 2)
split = 46 if devices == 1 else 32
mapping = {
    "model.embed_tokens": 0,
    "model.rotary_emb": 0,
    "model.norm": devices - 1,
    "lm_head": devices - 1,
}
mapping.update(
    {
        f"model.layers.{i}": (0 if i < split else ("cpu" if devices == 1 else 1))
        for i in range(64)
    }
)
print("Loading BF16 checkpoint", torch.cuda.get_device_name(), flush=True)
model = (
    AutoModelForCausalLM.from_pretrained(
        str(folder),
        dtype=torch.bfloat16,
        device_map=mapping,
        offload_buffers=True,
        attn_implementation="sdpa",
        local_files_only=True,
    )
    .eval()
    .requires_grad_(False)
)
print("Loaded", flush=True)
# Some optional recurrent Triton kernels assume the current CUDA device
# follows the block input. Set it explicitly in a layer-sharded forward.
if devices == 2:
    from functools import wraps

    def on_device(original, device):
        @wraps(original)
        def wrapped(*args, **kwargs):
            with torch.cuda.device(device):
                return original(*args, **kwargs)

        return wrapped

    for i, layer in enumerate(model.model.layers):
        layer.forward = on_device(layer.forward, int(i >= split))
# Inspect the separate forward-pass timing reference. Use the matched L40S table for
# final latency claims.


def sync():
    for device in range(devices):
        torch.cuda.synchronize(device)


tasks = sorted({r["task"] for r in cases})
selected = []
for task in tasks:
    group = [r for r in cases if r["task"] == task]
    med = statistics.median(len(r["ids"]) for r in group)
    selected.append(min(group, key=lambda r: abs(len(r["ids"]) - med)))
median_length = statistics.median(len(r["ids"]) for r in cases)
selected.append(min(cases, key=lambda r: abs(len(r["ids"]) - median_length)))
selected = list({r["index"]: r for r in selected}.values())


def timed(ids, cache=None):
    sync()
    start = time.perf_counter()
    result = model(
        input_ids=ids, use_cache=True, past_key_values=cache, logits_to_keep=1
    )
    sync()
    ms = (time.perf_counter() - start) * 1000
    return result, ms


@torch.inference_mode()
def run(case, repeat):
    ids = torch.tensor([case["ids"]], device="cuda")
    full, prefill = timed(ids)
    baseline = full.logits[0, -1].float()
    del full
    prefix = model(input_ids=ids[:, :-1], use_cache=True, logits_to_keep=1)
    single, decode = timed(ids[:, -1:], prefix.past_key_values)
    last = single.logits[0, -1].float()
    assert torch.isfinite(last).all() and torch.isfinite(baseline).all()
    cosine = torch.nn.functional.cosine_similarity(last, baseline, dim=0).item()
    assert cosine > 0.99, cosine
    return dict(
        item=case["item"],
        task=case["task"],
        length=ids.size(1),
        repeat=repeat,
        prefill_ms=prefill,
        cached_ms=decode,
        logit_cosine=cosine,
        same_argmax=last.argmax().item() == baseline.argmax().item(),
    )


rows = []
out = ROOT / "results" / ("qforward-time-" + os.environ["SLURM_JOB_ID"] + ".json")
from hlens.device import staged_dispatch

for iteration in range(4):
    for case in selected:
        with staged_dispatch() if devices == 2 else nullcontext():
            row = run(case, iteration)
        if iteration:
            rows.append(row)
            data = dict(
                gpu=torch.cuda.get_device_name(),
                gpu_count=devices,
                resident_layers=(64 if devices == 2 else split),
                revision=REV,
                prompts=len(selected),
                expected_trials=3 * len(selected),
                trials=rows,
            )
            temp = out.with_suffix(".tmp")
            temp.write_text(json.dumps(data, indent=2))
            temp.replace(out)
        print(
            iteration,
            row["item"],
            row["length"],
            round(row["cached_ms"], 2),
            round(row["prefill_ms"], 2),
            flush=True,
        )
