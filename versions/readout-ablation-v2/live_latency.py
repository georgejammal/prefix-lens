"""Paired cached greedy generation with concurrent, bounded readout work."""

import argparse
import inspect
import json
import os
import random
import socket
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from time import perf_counter

import sys
from pathlib import Path

if __name__ == "__main__" and sys.argv[1:2] == ["qwen"]:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "three-lens-evals"))
    from host_memory import start

    start("qwen-latency")

import numpy as np
import torch
from hlens.device import staged_dispatch
from workspace_lens import get_hf_model
from score import audit_scan, project, weights
from search import evaluate
from settings import CAPTURE, N, REV, RESULTS, RUN, schedules

MODES = (
    "normal",
    "jpp-seven",
    "jpp-full",
    "logit-seven",
    "logit-full",
    "mix-jpp-seven",
    "mix-jpp-full",
    "mix-logit-seven",
    "mix-logit-full",
)
STEPS = 5


def paired_model(kind):
    if kind == "olmo":
        from meeting_olmo import open_model

        return open_model()
    layout = {
        "model.embed_tokens": 0,
        "model.rotary_emb": 0,
        "model.norm": 1,
        "lm_head": 1,
    }
    layout.update({f"model.layers.{i}": int(i >= 30) for i in range(64)})
    return get_hf_model(
        "Qwen/Qwen3.6-27B",
        revision=REV[kind],
        attn_implementation="sdpa",
        device_map=layout,
    )


class Worker:
    def __init__(self, params, mode, kind, record, stage):
        self.head, self.gain, self.maps, self.mask = params
        self.mix = mode.startswith("mix-")
        self.depths = schedules(N[kind])[mode.split("-")[-1]]
        if "logit" in mode:
            self.maps = None
        word = next(iter(record["labels"]))
        self.labels = {word: record["labels"][word]}
        self.length = 0
        self.capacity = (record["length"] + STEPS) * len(self.depths)
        self.cache = self.singles = None
        self.stage = stage
        self.streams = {
            i: torch.cuda.Stream(device=i) for i in range(torch.cuda.device_count())
        }

    @torch.inference_mode()
    def consume(self, frame, events):
        begin = perf_counter()
        with ExitStack() as stack:
            for i, stream in self.streams.items():
                stack.enter_context(torch.cuda.stream(stream))
                if i in events:
                    stream.wait_event(events[i])
            # Record all consumer streams before dropping tensor references.
            # Group each device's consecutive layers to pay one transfer per shard.
            blocks = []
            for i in sorted(events):
                src = [frame[l] for l in self.depths if frame[l].device.index == i]
                data = torch.stack([x[0] if self.mix else x[0, -1:] for x in src])
                for x in src:
                    x.record_stream(self.streams[i])
                if i and self.stage:
                    data = data.cpu()
                blocks.append(data.to(self.head.device))
            blocks = torch.cat(blocks) if len(blocks) > 1 else blocks[0]
            # Placement is monotonic in depth for both model layouts.
            scores = project(
                blocks.float(), self.depths, self.maps, self.head, self.gain, self.mask
            )
            if self.mix:
                if self.cache is None:
                    self.cache = scores.new_empty((self.capacity, scores.size(1)))
                start = self.length * len(self.depths)
                self.length += blocks.size(1)
                end = self.length * len(self.depths)
                self.cache[start:end].copy_(scores)
                coords = [(t, l) for t in range(self.length) for l in self.depths]
                table = evaluate(
                    self.cache[:end],
                    coords,
                    self.length - 1,
                    self.labels,
                    modes=("prefix",),
                    previous_singles=self.singles,
                )
                self.singles = table["single_ranks"]
                ranks = [self.singles, table["pair_ranks"]]
                ranks.extend(table[f"prefix_0_{k}_ranks"] for k in range(3, 7))
                result = min(int(x.min()) for x in ranks if x.size)
                candidates = sum(x.size for x in ranks)
            else:
                # Rank changes at a top-ten tie do not affect the cost comparison;
                # use the same stable top-ten utility as the archived live baseline.
                from live import top_ten

                result = int(top_ten(scores).reshape(-1).unique().numel())
                candidates = len(self.depths)
            self.streams[0].synchronize()
        return dict(
            ready=perf_counter(),
            begin=begin,
            result=result,
            candidates=candidates,
            projected=len(scores),
            cache_used_bytes=(self.length * len(self.depths) * scores.size(1) * 4),
        )


@torch.inference_mode()
def measure(model, params, kind, rec, mode, stage):
    ids = torch.tensor([rec["ids"]], device=model.input_device)
    worker = None if mode == "normal" else Worker(params, mode, kind, rec, stage)
    devices = range(torch.cuda.device_count())
    for i in devices:
        torch.cuda.synchronize(i)
        torch.cuda.reset_peak_memory_stats(i)
    resident = [torch.cuda.memory_allocated(i) for i in devices]
    kv = None
    frame, futures, pending = {}, [], deque()
    tokens, delivered = [], []
    kwargs = (
        {"logits_to_keep": 1}
        if "logits_to_keep" in inspect.signature(model._hf_model.forward).parameters
        else {}
    )
    start = perf_counter()
    with ExitStack() as stack:
        if worker:
            pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
            for layer in worker.depths:

                def hook(module, inputs, out, l=layer):
                    frame[l] = out if torch.is_tensor(out) else out[0]

                stack.callback(model.layers[layer].register_forward_hook(hook).remove)

            def submit(*_):
                if len(pending) >= 2:
                    pending.popleft().result()
                assert len(frame) == len(worker.depths)
                events = {
                    i: torch.cuda.current_stream(i).record_event()
                    for i in {v.device.index for v in frame.values()}
                }
                task = pool.submit(worker.consume, frame.copy(), events)
                frame.clear()
                futures.append(task)
                pending.append(task)

            stack.callback(
                model.layers[worker.depths[-1]].register_forward_hook(submit).remove
            )
        for step in range(STEPS):
            out = model._hf_model(
                input_ids=ids, past_key_values=kv, use_cache=True, **kwargs
            )
            kv = out.past_key_values
            token = int(out.logits[0, -1].argmax().item())
            tokens.append(token)
            delivered.append(perf_counter() - start)
            ids = torch.tensor([[token]], device=model.input_device)
    frames = [f.result() for f in futures]
    for f in frames:
        f["ready"] -= start
        f["begin"] -= start
    assert len(frames) == (STEPS if worker else 0)
    return dict(
        uid=rec["uid"],
        task=rec["task"],
        mode=mode,
        query=next(iter(rec["labels"])),
        length=rec["length"],
        tokens=tokens,
        delivery_s=delivered,
        frames=frames,
        ttft_s=delivered[0],
        decode_s_per_token=(delivered[-1] - delivered[0]) / (STEPS - 1),
        generation_s=delivered[-1],
        complete_s=max([delivered[-1], *[f["ready"] for f in frames]]),
        resident_bytes=resident,
        peak_bytes=[torch.cuda.max_memory_allocated(i) for i in devices],
    )


def main(kind):
    import pandas as pd
    from h_prepare import pinned_revision
    from live import top_ten  # preload outside timed trials

    torch.set_float32_matmul_precision("highest")
    stage = False
    if kind == "qwen":
        for i in range(2):
            signal = torch.arange(1709, dtype=torch.float32, device=f"cuda:{i}")
            stage |= not torch.equal(signal.cpu(), signal.to(f"cuda:{1 - i}").cpu())
    out = RESULTS / "live-latency" / kind / os.environ["SLURM_JOB_ID"]
    out.mkdir(parents=True, exist_ok=True)
    cases = json.loads((RUN / f"{kind}.json").read_text())
    records = []
    for task in sorted({c["task"] for c in cases}):
        grp = sorted(
            (c for c in cases if c["task"] == task),
            key=lambda c: (c["length"], c["index"]),
        )
        case = grp[len(grp) // 2]
        # The earlier capture already contains exactly these IDs and query forms.
        path = CAPTURE.parent / "targeted-readout-v1" / kind / f"{case['index']:03d}.pt"
        rec = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        assert (
            all(rec[k] == v for k, v in case.items()) and rec["revision"] == REV[kind]
        )
        records.append(rec)
    with staged_dispatch() if stage else nullcontext():
        model = paired_model(kind)
        name = "Qwen/Qwen3.6-27B" if kind == "qwen" else "allenai/Olmo-3-7B-Instruct"
        assert pinned_revision(name, model) == REV[kind]
        model._hf_model.eval().requires_grad_(False)
        params = weights(kind)
        audit_scan()
        (out / "hardware.json").write_text(
            json.dumps(
                dict(
                    host=socket.gethostname(),
                    staged=stage,
                    gpu=[
                        torch.cuda.get_device_name(i)
                        for i in range(torch.cuda.device_count())
                    ],
                    placement=getattr(model._hf_model, "hf_device_map", None)
                    or {
                        str(d): sum(
                            v.numel()
                            for v in model._hf_model.parameters()
                            if v.device == d
                        )
                        for d in {v.device for v in model._hf_model.parameters()}
                    },
                    revision=REV[kind],
                    torch=torch.__version__,
                    cuda=torch.version.cuda,
                ),
                default=str,
            )
        )
        baseline = {}
        outputs = {}
        for mode in MODES:
            row = measure(model, params, kind, records[0], mode, stage)
            assert row["tokens"] == baseline.setdefault(
                records[0]["uid"], row["tokens"]
            )
        print("Passed warmup and token parity", kind, flush=True)
        rows = []
        with (out / "trials.jsonl").open("w", buffering=1) as log:
            for repeat in range(3):
                for i, rec in enumerate(records):
                    modes = list(MODES)
                    random.Random(51 + repeat * 100 + i).shuffle(modes)
                    for mode in modes:
                        row = measure(model, params, kind, rec, mode, stage)
                        assert row["tokens"] == baseline.setdefault(
                            rec["uid"], row["tokens"]
                        )
                        ranks = [frame["result"] for frame in row["frames"]]
                        assert ranks == outputs.setdefault((rec["uid"], mode), ranks)
                        row["repeat"] = repeat
                        print(json.dumps(row), file=log)
                        rows.append(row)
                    print("finished", repeat, rec["uid"], flush=True)
        df = pd.DataFrame(rows)
        metrics = ["ttft_s", "decode_s_per_token", "generation_s", "complete_s"]
        paired = df.join(
            df[df["mode"] == "normal"].set_index(["uid", "repeat"])[metrics],
            on=["uid", "repeat"],
            rsuffix="_normal",
        )
        for key in metrics:
            paired[key + "_added_ms"] = 1000 * (paired[key] - paired[key + "_normal"])
            paired[key + "_ratio"] = paired[key] / paired[key + "_normal"]
        cols = [c for c in paired if c.endswith(("_added_ms", "_ratio"))]
        paired[["mode", "uid", "repeat", *metrics, *cols]].to_csv(
            out / "paired.csv", index=False
        )
        paired.groupby("mode")[cols].median().to_csv(out / "median.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=N)
    main(parser.parse_args().model)
