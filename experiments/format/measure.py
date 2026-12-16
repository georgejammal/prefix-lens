"""Paired formatting check with frozen readers and the released J++ next-token rule.

Run on one model at a time, from jpp_lens. Never modify any source splits or fits.
Keep all ranks and first-token decisions, including ineligible examples. Aggregate
offline after excluding any prompt that contributed to calibration.
"""

import hashlib
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import torch
import transformers
from engine import (
    GEMMA_READY,
    MODELS,
    Engine,
    read,
    save,
    scores,
    staged_dispatch,
    tok_forms,
)
from lens_evals.eval_utils import next_token_matches_target
from lens_evals.readout_evals.readout_eval_items import (
    READOUT_EVAL_SPECS,
    load_readout_eval_items,
)
from lens_evals.readout_evals.readout_evals import readout_position
from workspace_lens.utils import final_position_model_logits

ROOT = Path(os.environ.get("STUDY_WORK", Path.cwd().parent)).parent
DEST = ROOT / "outputs" / "format-audit-v1"
TASKS = ("poetry", "multihop", "multilingual", "order-ops", "typo", "association")
CHECKPOINT = 10


def make_engine(kind):
    """Allow room for the 6.8 GB of Gemma Jacobians on the first 24 GB card."""
    if kind != "gemma" or torch.cuda.device_count() != 3:
        return Engine(kind)
    cls = transformers.Gemma4ForConditionalGeneration
    original = cls.from_pretrained

    def load(*args, **kwargs):
        # The engine's default split for three larger GPUs is 15 / 23 / 22.
        # With the tied token embeddings and the lens, use 14 / 23 / 23.
        mapping = kwargs["device_map"]
        for j in range(60):
            mapping[f"model.language_model.layers.{j}"] = int(j >= 14) + int(j >= 37)
        return original(*args, **kwargs)

    with patch.object(cls, "from_pretrained", load):
        return Engine(kind)


def ranks(e, ids, labels, math):
    if not labels:
        return {}
    with staged_dispatch() if e.kind == "gemma" else nullcontext():
        (a, b), _ = e.readout(ids, math)
    assert len(a) == len(b) == e.n
    mask = set(e.masks["arithmetic" if math else "general"].tolist())
    assert all(set(v) - mask for v in labels.values())
    return {
        name: scores(v, list(labels.values())).T.tolist()
        for name, v in [("J++", a), ("Prefix", b)]
    }


def check(e, text, target, x):
    """Call the exact upstream grader, native forward, and cached greedy decoder."""
    tok = e.tok
    grade = final_position_model_logits(e.m, text, 512)
    hf = e.m._hf_model
    native = (
        hf(input_ids=x, use_cache=False, logits_to_keep=1, return_dict=True)
        .logits[0, -1]
        .float()
        .cpu()
    )
    a, b = int(grade.argmax()), int(native.argmax())
    record = {
        "pred_id": a,
        "pred": tok.decode([a]),
        "native_id": b,
        "native": tok.decode([b]),
        "grade": next_token_matches_target(tok.decode([a]), target),
        "native_grade": next_token_matches_target(tok.decode([b]), target),
        "logit_diff": float((grade - native).abs().max()),
        "top5": [tok.decode([i]) for i in grade.topk(5).indices.tolist()],
    }
    # Cache is enabled here. Three tokens can expose a word preceded by markup.
    # Compare the first one only for parity with the upstream eligibility check.
    kwargs = {
        "input_ids": x,
        "attention_mask": torch.ones_like(x),
        "max_new_tokens": 3,
        "do_sample": False,
        "use_cache": True,
    }
    try:
        out = hf.generate(**kwargs)
    except (
        TypeError,
        ValueError,
        RuntimeError,
        AttributeError,
        IndexError,
        KeyError,
    ) as ex:
        if e.kind == "gemma" or "device-side assert" in str(ex):
            print("Failed continuation", repr(text), a, b, flush=True)
            raise
        # Preserve both independent forward checks and flag any generation exception.
        record["generation_error"] = repr(ex)[:400]
        if not hasattr(e, "warned"):
            print("GENERATION ISSUE", repr(ex), flush=True)
            e.warned = True
    else:
        gen = out[0, x.size(1) :].tolist()
        record.update(
            gen_ids=gen,
            gen_text=tok.decode(gen),
            gen_first=tok.decode(gen[:1]),
            gen_grade=next_token_matches_target(tok.decode(gen[:1]), target),
        )
    return record


def single(e, item):
    key = item.eval_slug
    math = key == "order-ops"
    target = item.correctness_target()
    labels = {w: t for w in item.intermediates if (t := tok_forms(e.tok, w, math))}
    row = {
        "task": key,
        "item": item.name,
        "target": target,
        "labels": labels,
        "has_space": item.prompt.endswith(" "),
    }
    for mode, text in [("raw", item.prompt), ("trim", item.prompt.removesuffix(" "))]:
        if mode == "trim" and text == item.prompt:
            row[mode] = row["raw"]
            continue
        x = e.m.encode(text, max_length=512)
        ids = x[0].tolist()
        assert ids == e.encode(text) and len(ids) < 512
        pos = readout_position(x, e.tok, READOUT_EVAL_SPECS[key].readout_rule)
        prefix = ids[: pos + 1]
        record = {"ids": ids, "position": pos, "last": e.tok.decode(ids[-1:])}
        if target is not None:
            completed = e.encode(item.prompt + target)
            record["stable"] = completed[: len(ids)] == ids
            record.update(check(e, text, target, x))
        # The poetry readout lies before the modified completion. Reuse only for
        # byte-identical token histories and only within this one prompt.
        if mode == "trim" and prefix == row["raw"]["ids"][: row["raw"]["position"] + 1]:
            record["ranks"] = row["raw"]["ranks"]
        else:
            record["ranks"] = ranks(e, prefix, labels, math)
        row[mode] = record
    return row


@torch.no_grad()
def run(kind):
    start = time.monotonic()
    out = DEST / kind
    out.mkdir(exist_ok=True, parents=True)
    e = make_engine(kind)
    assert e.n == {"gemma": 59, "qwen": 63, "olmo": 31}[kind]
    rev = read(GEMMA_READY)["revision"] if kind == "gemma" else MODELS[kind][1]
    settings = {
        "model": kind,
        "revision": rev,
        "job": os.environ.get("SLURM_JOB_ID"),
        "device": torch.cuda.get_device_name(),
        "gpus": torch.cuda.device_count(),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "template_available": bool(getattr(e.tok, "chat_template", None)),
        "applied_template": False,
        "bos": e.tok.bos_token_id,
        "eos": e.tok.eos_token_id,
        "layers": e.n,
        "heads": e.order,
        "weights": hashlib.sha256(
            b"".join(x.cpu().numpy().tobytes() for x in e.interaction.parameters())
        ).hexdigest(),
    }
    save(out / "settings.json", settings)
    print("MODEL READY", kind, rev, time.monotonic() - start, flush=True)
    # Match the independent Gemma audit by leaving native generation unpatched.
    # The original lens still uses its staged multi-device transfer path in ranks().
    with nullcontext() if kind == "gemma" else staged_dispatch():
        for task in TASKS:
            items = load_readout_eval_items(slugs=[task])
            for off in range(0, len(items), CHECKPOINT):
                path = out / f"{task}.{off:03d}.json"
                batch = items[off : off + CHECKPOINT]
                if not path.exists():
                    rows = []
                    for it in batch:
                        if not off and not rows:
                            print("CHECK", task, it.name, flush=True)
                        rows.append(single(e, it))
                        if not off and len(rows) == 1:
                            print("CHECKED", task, it.name, flush=True)
                    save(path, rows)
                else:
                    rows = read(path)
                assert [(r["task"], r["item"]) for r in rows] == [
                    (task, it.name) for it in batch
                ]
                print(
                    "PROGRESS",
                    kind,
                    task,
                    off + len(batch),
                    "/",
                    len(items),
                    "raw/trim hits in chunk",
                    *[
                        sum(r[k].get("grade", False) for r in rows)
                        for k in ("raw", "trim")
                    ],
                    "seconds",
                    round(time.monotonic() - start, 2),
                    flush=True,
                )
    save(
        out / "done.json",
        {
            "tasks": TASKS,
            "seconds": time.monotonic() - start,
            "gpu_peaks": [
                torch.cuda.max_memory_allocated(i)
                for i in range(torch.cuda.device_count())
            ],
        },
    )
    print("COMPLETE", kind, flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
