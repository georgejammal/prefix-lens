"""Paired latency/availability measurements on identical greedy cached generation."""

import argparse
import hashlib
import json
import os
import random
import time
from contextlib import nullcontext

import torch
from depth_common import ROOT
from hlens.device import staged_dispatch
from live import Weights, observe_generation
from prepare import DATA
from sweep_profiles import NEAR_FAMILIES, PREFIX_FAMILIES, evidence_files

PROMPTS = [
    "released-000",
    "released-040",
    "released-105",
    "released-182",
    "released-264",
]
MODES = [
    "normal",
    "seven:all",
    "all:all",
    "mixed:all",
    "mixed:buffer",
    "seven:prompt",
    "all:prompt",
    "mixed:prompt",
]


@torch.inference_mode()
def run(model, weights, uid, ids, mode, tokens, repeat):
    lens, cadence = ("", "") if mode == "normal" else mode.split(":")
    readids = []
    generated = []
    delivered = []
    preds = []
    frames = []
    cache = None
    x = ids
    torch.cuda.synchronize(model.input_device)
    devices = list(range(torch.cuda.device_count()))
    resident = [torch.cuda.memory_allocated(i) / 2**20 for i in devices]
    for i in devices:
        torch.cuda.reset_peak_memory_stats(i)
    start = time.perf_counter()
    scope = (
        observe_generation(
            model,
            weights,
            lens,
            uid,
            preds.append,
            prompt_only=cadence == "prompt",
            pending=tokens if cadence == "buffer" else 3,
        )
        if lens
        else nullcontext()
    )
    with scope:
        for step in range(tokens):
            out = model._hf_model(
                input_ids=x, past_key_values=cache, use_cache=True, logits_to_keep=1
            )
            cache = out.past_key_values
            next_id = out.logits[:, -1].argmax(dim=-1)
            if lens and (cadence != "prompt" or not step):
                frames.append(step)
            generated.append(next_id.item())
            delivered.append(time.perf_counter() - start)
            x = next_id.reshape(1, 1).to(model.input_device)
    ready = []
    digest = hashlib.sha256()
    for future in preds:
        cpu, finished = future.result()
        digest.update(cpu.numpy().tobytes())
        ready.append(finished - start)
        readids.append(cpu.numel())
    end = max([delivered[-1], *ready])
    return {
        "uid": uid,
        "mode": mode,
        "repeat": repeat,
        "prompt_tokens": ids.size(1),
        "tokens": generated,
        "delivery": delivered,
        "resident_mib": resident,
        "peak_mib": [torch.cuda.max_memory_allocated(i) / 2**20 for i in devices],
        "ready": ready,
        "frames": frames,
        "union_sizes": readids,
        "digest": digest.hexdigest(),
        "generation_s": delivered[-1],
        "complete_s": end,
        "readout_lag": [max(0, r - delivered[i]) for r, i in zip(ready, frames)],
    }


@torch.inference_mode()
def audit(model, w, uid, ids):
    """Compare online incremental updates with independent full-prefix recomputation."""

    import numpy as np
    from capture_prefix import DEPTHS
    from evidence import library, top_ids
    from fit_mixtures import normalize
    from jlens.hooks import ActivationRecorder
    from live import ReadoutState, top_ten
    from prefix_evidence import choices

    with torch.cuda.device(w.device):
        generator = torch.Generator(device=w.device).manual_seed(17)
        test = torch.randint(
            -3, 4, (32, 512), generator=generator, device=w.device
        ).bfloat16()
        assert torch.equal(top_ten(test), top_ids(test)[:, :10])
        state = ReadoutState(w, "mixed", uid)
        with ActivationRecorder(model.layers, at=range(63)) as rec:
            a = model._hf_model(input_ids=ids, use_cache=True, logits_to_keep=1)
            raw = dict(rec.activations)
            once = state.evaluate(raw)
            archived_states = torch.load(
                DATA / "transported" / (uid + ".pt"),
                map_location=w.device,
                weights_only=True,
            )[:, 0]
            min_cosine = (
                torch.nn.functional.cosine_similarity(
                    archived_states, state.near[:, -1], dim=-1
                )
                .min()
                .item()
            )
            if min_cosine < 0.95 or not np.isfinite(min_cosine):
                raise RuntimeError(
                    f"live Qwen residuals disagree with the archived checkpoint: {min_cosine}"
                )
            step = a.logits[:, -1].argmax(-1).reshape(1, 1).to(model.input_device)
            model._hf_model(
                input_ids=step,
                past_key_values=a.past_key_values,
                use_cache=True,
                logits_to_keep=1,
            )
            two = state.evaluate(rec.activations)
        # Recompute the two reduced sweeps from scratch. Use the same numerical
        # transport to isolate caching, view generation and top-ten extraction.
        buffer = torch.zeros(w.vocab, device=w.device, dtype=torch.bool)
        near = state.near[
            :, [max(0, state.near.size(1) - 1 - i) for i in (0, 1, 2, 4)]
        ].flatten(0, 1)
        for name, (slots, weight) in library("row5").items():
            slots = torch.as_tensor(slots, device=w.device)
            weight = torch.as_tensor(weight, device=w.device)
            source = (
                near - w.center.flatten(0, 1)
                if name in ("center4", "contrast4")
                else near
            )
            vectors = (source[slots] * weight[:, :, None]).sum(1)
            for chunk in vectors.split(96):
                logits = w.decode(chunk)
                logits.index_fill_(1, w.excluded, -torch.inf)
                buffer.index_fill_(0, top_ids(logits)[:, :10].reshape(-1).long(), True)
        z = state.far
        n = normalize(z)
        c = normalize(z - w.center[DEPTHS, 0][:, None])
        far = [
            z[:, :-1].flatten(0, 1),
            c[:, :-1].flatten(0, 1),
            (n[:, 1:] - 0.65 * n[:, :-1]).flatten(0, 1),
        ]
        for k, (l, t, weight) in choices(uid, state.length, w.device).items():
            far.append((n[l, t] * weight[:, :, None]).sum(1))
            if k == 4:
                far.append((c[l, t] * weight[:, :, None]).sum(1))
        for views in far:
            for chunk in views.split(96):
                logits = w.decode(chunk)
                logits.index_fill_(1, w.excluded, -torch.inf)
                buffer.index_fill_(0, top_ids(logits)[:, :10].reshape(-1).long(), True)
        reference = buffer.nonzero().flatten().int().cpu()
        live = set(two.tolist())
        ref = set(reference.tolist())
        if live != ref:
            print(
                "Numerical discrepancy vs reference batch width",
                len(live - ref),
                len(ref - live),
                flush=True,
            )
        # Existing archived activations on other devices/batch shapes can differ
        # slightly. Measure parity separately from the same-state replay.
        archived = set()
        for path, names in evidence_files(ROOT / "results/multiway-v1", "row5", uid):
            with np.load(path) as d:
                archived_names = d["families"].tolist()
                indices = [archived_names.index(name) for name in names]
                archived.update(d["ids"][d["best"][indices].min(0) <= 10].tolist())
        actual = set(once.tolist())
        return {
            "uid": uid,
            "tie_test": True,
            "min_cosine_vs_archived_states": min_cosine,
            "step_live": len(live),
            "step_reference": len(ref),
            "live_only": len(live - ref),
            "reference_only": len(ref - live),
            "archived_jaccard": len(archived & actual) / len(archived | actual),
            "archived": len(archived),
            "live_prefill": len(actual),
        }


def benchmark(model, worker, argv):
    signal = torch.arange(25013, dtype=torch.float32).remainder(37) + 1
    failed = []
    for src in range(worker + 1):
        x = signal.to(torch.device("cuda", src))
        for dst in range(worker + 1):
            if not torch.equal(x.to(torch.device("cuda", dst)).cpu(), signal):
                failed.append((src, dst))
    print("GPU pairs requiring host staging", failed, flush=True)
    model_devices = set(model._hf_model.hf_device_map.values())
    guard = (
        staged_dispatch()
        if any(a in model_devices and b in model_devices for a, b in failed)
        else nullcontext()
    )
    with guard:
        benchmark_checked(model, worker, argv, failed)


def benchmark_checked(model, worker, argv, failed):
    p = argparse.ArgumentParser()
    p.add_argument("--tokens", type=int, default=8)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--long-tokens", type=int, default=32)
    p.add_argument("--skip-long", action="store_true")
    args = p.parse_args(argv)
    out = ROOT / "results/live-readout" / os.environ.get("SLURM_JOB_ID", "manual")
    out.mkdir(parents=True, exist_ok=True)
    prompts = json.loads(
        (ROOT / "prompt-selected-run/visible-prompts.json").read_text()
    )["released"]
    enc = {r["uid"]: model.encode(r["text"]) for r in prompts if r["uid"] in PROMPTS}
    print("Model baseline smoke", flush=True)
    print(
        run(model, None, PROMPTS[0], enc[PROMPTS[0]], "normal", 3, -1)["tokens"],
        flush=True,
    )
    print("Loading readout weights", flush=True)
    w = Weights(worker, model)
    w.staged_sources = {a for a, b in failed if b == worker}
    native_kwargs = {
        "input_ids": enc[PROMPTS[0]],
        "do_sample": False,
        "min_new_tokens": 3,
        "max_new_tokens": 3,
    }
    native_base = model._hf_model.generate(**native_kwargs)
    futures = []
    with observe_generation(model, w, "seven", PROMPTS[0], futures.append):
        native_probe = model._hf_model.generate(**native_kwargs)
    assert torch.equal(native_base, native_probe) and len(futures) == 3
    check = audit(model, w, PROMPTS[0], enc[PROMPTS[0]])
    check["native_generate_unchanged"] = True
    (out / "audit.json").write_text(json.dumps(check, indent=2))
    print("Audit", check, flush=True)
    for mode in ("normal", "seven:all", "all:all", "mixed:all"):
        run(model, w, PROMPTS[0], enc[PROMPTS[0]], mode, 3, -1)
    metadata = {
        "mixed_profile": "row5",
        "mixed_families": NEAR_FAMILIES["row5"] + PREFIX_FAMILIES,
        "peer_paths_requiring_host_staging": failed,
        "devices": [
            torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
        ],
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "model_dtype": str(next(model._hf_model.parameters()).dtype),
        "model_map": model._hf_model.hf_device_map,
        "shared_readout_gpu": os.environ.get("LIVE_SHARED_GPU") == "1",
        "options": vars(args),
        "modes": MODES,
        "job": os.environ.get("SLURM_JOB_ID"),
    }
    (out / "hardware.json").write_text(json.dumps(metadata, indent=2))
    verify = {}
    with (out / "timings.jsonl").open("w", buffering=1) as log:
        for repeat in range(args.repeats):
            for pi, uid in enumerate(PROMPTS):
                modes = MODES.copy()
                random.Random(4321 + 100 * repeat + pi).shuffle(modes)
                for mode in modes:
                    row = run(model, w, uid, enc[uid], mode, args.tokens, repeat)
                    assert row["tokens"] == verify.setdefault(uid, row["tokens"])
                    if mode.startswith("mixed:") and mode != "mixed:prompt":
                        key = ("mix", uid)
                        assert row["digest"] == verify.setdefault(key, row["digest"])
                    print(json.dumps(row), file=log)
                print("Completed", repeat, uid, flush=True)
    if args.skip_long:
        (out / "done").write_text("ok\n")
        return
    with (out / "long-timings.jsonl").open("w", buffering=1) as log:
        for repeat in range(1):
            for pi, uid in enumerate(PROMPTS):
                modes = [mode for mode in MODES if mode != "mixed:buffer"]
                random.Random(8401 + 100 * repeat + pi).shuffle(modes)
                for mode in modes:
                    row = run(model, w, uid, enc[uid], mode, args.long_tokens, repeat)
                    assert row["tokens"] == verify.setdefault(
                        ("long", uid), row["tokens"]
                    )
                    print(json.dumps(row), file=log)
                print("Long generation completed", repeat, uid, flush=True)
    (out / "done").write_text("ok\n")
