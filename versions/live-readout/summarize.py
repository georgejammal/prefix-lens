"""Render paired latency comparisons from completed, synchronized requests."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

import numpy as np

LABELS = {
    "normal": "Normal generation",
    "seven:all": "J++ seven layers, every step",
    "all:all": "J++ all 63 layers, every step",
    "mixed:all": "Full mixture, every step (3 pending)",
    "mixed:buffer": "Full mixture, every step (8 pending)",
    "seven:prompt": "J++ seven layers, prompt only",
    "all:prompt": "J++ all 63 layers, prompt only",
    "mixed:prompt": "Full mixture, prompt only",
}


def measures(rows, mixed_profile=None):
    base = {(r["uid"], r["repeat"]): r for r in rows if r["mode"] == "normal"}
    data = []
    for key, label in LABELS.items():
        group = [r for r in rows if r["mode"] == key]
        if not group:
            continue
        if key.startswith("mixed:") and mixed_profile == "row5":
            label = label.replace("Full mixture", "Row 5 reduced mixture")
        assert len(group) == len(base)
        b = [base[r["uid"], r["repeat"]] for r in group]
        assert all(r["tokens"] == s["tokens"] for r, s in zip(group, b))

        def med(field, group=group):
            return median(r[field] for r in group)

        def paired(field, group=group, b=b):
            return 100 * (
                median(r[field] / s["generation_s"] for r, s in zip(group, b)) - 1
            )

        # Quantify sampling variability across prompts, retaining each prompt's repeated requests.
        by_uid = {}
        for r, s in zip(group, b):
            by_uid.setdefault(r["uid"], []).append(
                100 * (r["generation_s"] / s["generation_s"] - 1)
            )
        values = np.array([median(v) for v in by_uid.values()])
        rng = np.random.default_rng(17)
        boot = np.median(rng.choice(values, (10000, len(values))), axis=1)
        data.append(
            {
                "mode": key,
                "label": label,
                "n": len(group),
                "tokens": len(group[0]["tokens"]),
                "generation_s": med("generation_s"),
                "slowdown": paired("generation_s"),
                "complete_s": med("complete_s"),
                "complete_slowdown": paired("complete_s"),
                "ttft_ms": 1000 * median(r["delivery"][0] for r in group),
                "p95gap_ms": 1000
                * np.quantile(
                    np.concatenate([np.diff(r["delivery"]) for r in group]), 0.95
                ),
                "first_readout_s": median(r["ready"][0] for r in group)
                if key != "normal"
                else None,
                "tail_s": median(r["complete_s"] - r["generation_s"] for r in group),
                "worker_peak_gib": median(r["peak_mib"][-1] / 1024 for r in group),
                "largest_generator_peak_delta_mib": median(
                    max(
                        a - bb
                        for a, bb in zip(r["peak_mib"][:-1], base["peak_mib"][:-1])
                    )
                    for r, base in zip(group, b)
                ),
                "uid_delta_min": float(values.min()),
                "uid_delta_max": float(values.max()),
                "prompt_boot_lo": float(np.quantile(boot, 0.025)),
                "prompt_boot_hi": float(np.quantile(boot, 0.975)),
            }
        )
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=Path)
    p = parser.parse_args().raw
    assert (p / "done").exists()
    hardware = json.loads((p / "hardware.json").read_text())
    audit = json.loads((p / "audit.json").read_text())
    rows = [json.loads(l) for l in (p / "timings.jsonl").read_text().splitlines()]
    long = [json.loads(l) for l in (p / "long-timings.jsonl").read_text().splitlines()]
    assert len(rows) == 5 * len(hardware["modes"]) * hardware["options"]["repeats"]
    assert len(long) == 5 * 7
    profile = hardware.get("mixed_profile")
    short_data = measures(rows, profile)
    long_data = measures(long, profile)
    with (p.parent / "summary.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=short_data[0])
        writer.writeheader()
        writer.writerows(short_data + long_data)
    lines = [
        "# Live Qwen3.6-27B readout latency",
        "Five released prompts, one per benchmark task. All configurations ran the same BF16 checkpoint with cached, greedy, batch-one generation. Qwen was sharded across three RTX A5000 GPUs. A fourth A5000 served all readout configurations and sat idle in the normal-generation control. Model and readout weights were resident before timing. This environment used PyTorch's fallback Qwen linear-attention implementation.",
        "The full mixture computes the union of the top ten IDs from the near-position and whole-prefix J++ sweeps. The seven-layer control uses layers 8, 16, 24, 32, 40, 48 and 56. The all-layer control uses layers 0 through 62. Both controls use the same worker and deterministic masked vocabulary decoder as the mixture. Timings start before hook installation and include capture, data transfer, transport, vocabulary decoding and delivery of readouts to the CPU where applicable. Tokenization, checkpoint loading and final decoding of token IDs into text are outside the timer.",
        "Generation time ends when the last token ID is available to the application. All-ready time ends when both the tokens and requested readouts are available. A prompt-only run requests one readout during prefill. An every-step run also requests a readout at each cached decode forward. All modes retain every requested result. At the queue limit generation waits for the oldest pending frame. An eight-frame queue can buffer the entire short response.",
        "## Latency",
    ]
    if profile == "row5":
        lines.insert(
            lines.index("## Latency"),
            "The timed mixture used the reduced row 5 families: "
            + ", ".join(hardware["mixed_families"])
            + ".",
        )
    for ds, iters in ((short_data, hardware["options"]["repeats"]), (long_data, 1)):
        lines += [
            f"### {ds[0]['tokens']} generated tokens",
            f"Each configuration ran on five prompts with {iters} repeats per prompt. Run order was randomized within each prompt and repeat. Times are medians. Generation overhead is the median of the individual ratios to the matched normal-generation run.",
            "| Method | Generation (s) | Paired overhead | First token (ms) | First readout (s) | All ready (s) | Remaining after generation (s) |\n|---|---:|---:|---:|---:|---:|---:|",
        ]
        for x in ds:
            ready = (
                "—" if x["first_readout_s"] is None else f"{x['first_readout_s']:.3f}"
            )
            lines[-1] += (
                f"\n| {x['label']} | {x['generation_s']:.3f} | {x['slowdown']:+.1f}% | {x['ttft_ms']:.1f} | {ready} | {x['complete_s']:.3f} | {x['tail_s']:.3f} |"
            )
    lines += [
        "## GPU memory",
        "These are median peak allocations reported by PyTorch for 32 generated tokens. The additional generator memory is the largest paired peak increase among the three Qwen GPUs. The dedicated GPU holds the decoder and J++ matrices resident between requests.",
        "| Method | Extra peak on a Qwen GPU (MiB) | Dedicated GPU peak (GiB) |\n|---|---:|---:|",
    ]
    for x in long_data:
        if x["mode"] in ("seven:all", "all:all", "mixed:all", "mixed:prompt"):
            lines[-1] += (
                f"\n| {x['label']} | {x['largest_generator_peak_delta_mib']:.1f} | {x['worker_peak_gib']:.2f} |"
            )
    lines += [
        "## Correctness",
        f"A native Hugging Face generate call produced the same tokens with and without the live observer. All {len(rows) + len(long)} measured responses matched normal generation token for token within each prompt and length. The cached and buffered every-step policies produced matching per-frame output hashes. On the two-step audit, the incremental sweep returned {audit['step_live']:,} distinct IDs and the original dense reference decoder returned {audit['step_reference']:,}. There were {audit['live_only']} live-only and {audit['reference_only']} reference-only IDs. The prefill union's Jaccard agreement with the previously archived cohort capture was {100 * audit['archived_jaccard']:.2f}%. The archive used a separate forward pass and earlier saved endpoints. The latency cohort does not re-estimate five-task recall.",
        "## Reproduction",
        "The live hook accepts a batch of one and a dedicated readout GPU. Run the benchmark from the existing Slurm project using `sbatch live-readout/benchmark.sbatch`. For normal Hugging Face generation, wrap `model._hf_model.generate(...)` in `observe_generation(model, weights, 'mixed', uid, on_submit, prompt_only=True)`. The callback receives a future with the top-ten union for that frame. Consume its result off the generation thread. For a continuous stream, pass `prompt_only=False` and choose the maximum number of pending readouts. The context drains outgoing results when it closes.",
        f"[Run metadata]({p.name}/hardware.json) · [Parity audit]({p.name}/audit.json) · [Short request timings]({p.name}/timings.jsonl) · [Long request timings]({p.name}/long-timings.jsonl) · [All metrics and prompt variation](summary.csv)",
    ]
    (p.parent / "results.md").write_text("\n\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
