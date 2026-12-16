"""Check the released poetry grade. Does not refit the lenses or change the split.

Run from jpp_lens with the same installation and PYTHONPATH as implicit-v1.
The only text intervention is to move a trailing ASCII space into the continuation.
"""

import json
import os
import traceback
from pathlib import Path

import torch
from jlens import from_hf
from lens_evals.eval_utils import next_token_matches_target
from lens_evals.readout_evals.readout_eval_items import load_readout_eval_items
from lens_evals.readout_evals.readout_evals import readout_position
from transformers import AutoTokenizer, Gemma4ForConditionalGeneration
from workspace_lens.utils import final_position_model_logits

ROOT = Path(os.environ.get("STUDY_WORK", Path.cwd().parent)).parent
OUT = ROOT / "outputs" / "gemma-poetry-audit"
REV = "5bbc2fb1c1b2c611d06e3d9f23c170ba21659d89"
READY = Path(os.environ["IP_GEMMA_READY"])


def save(name, data):
    path = OUT / name
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    tmp.replace(path)


def load():
    cfg = json.loads(READY.read_text())
    assert cfg["revision"] == REV
    tok = AutoTokenizer.from_pretrained(cfg["model"], local_files_only=True)
    settings = {
        "revision": REV,
        "template_available": bool(getattr(tok, "chat_template", None)),
        "bos_token_id": tok.bos_token_id,
        "eos_token_id": tok.eos_token_id,
        "device": torch.cuda.get_device_name(),
        "job": os.environ.get("SLURM_JOB_ID"),
    }
    save("settings.json", settings)
    print("CONFIG", settings, flush=True)
    # Mirror the BF16 deployment. No need for any lens weights to grade completions.
    p = "model.language_model."
    mapping = {
        "model.vision_tower": 1,
        "model.embed_vision": 1,
        p + "embed_tokens": 0,
        p + "rotary_emb": 0,
        p + "norm": 0,
        "lm_head": 0,
    }
    mapping.update({p + f"layers.{j}": int(j >= 26) for j in range(60)})
    if torch.cuda.device_count() == 3:
        # Balance the tied embedding on the first device and vision tower on the last.
        mapping.update(
            {p + f"layers.{j}": int(j >= 18) + int(j >= 40) for j in range(60)}
        )
        mapping["model.vision_tower"] = mapping["model.embed_vision"] = 2
    hf = Gemma4ForConditionalGeneration.from_pretrained(
        cfg["model"],
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map=mapping,
        local_files_only=True,
    ).eval()
    return from_hf(hf, tokenizer=tok), hf, tok


@torch.no_grad()
def main():
    OUT.mkdir(exist_ok=True, parents=True)
    m, hf, tok = load()
    print("MODEL READY", flush=True)
    cases = load_readout_eval_items(slugs=["poetry"])
    results = []
    errors = {}
    for i, item in enumerate(cases):
        target = item.correctness_target()
        row = {
            "item": item.name,
            "target": target,
            "trailing_space": item.prompt.endswith(" "),
        }
        for mode, text in [
            ("raw", item.prompt),
            ("trim", item.prompt.removesuffix(" ")),
        ]:
            if mode == "trim" and item.prompt == text:
                row[mode] = row["raw"]
                continue
            x = m.encode(text, max_length=512)
            ids = x[0].tolist()
            pos = readout_position(x, tok, "last_newline")
            boundary = "" if not row["trailing_space"] or mode == "raw" else " "
            whole = tok(text + boundary + target, add_special_tokens=True).input_ids
            # Three independent paths, all evaluated on identical raw token IDs.
            grade = final_position_model_logits(m, text, 512)
            native = (
                hf(input_ids=x, use_cache=False, logits_to_keep=1, return_dict=True)
                .logits[0, -1]
                .float()
                .cpu()
            )
            a, b = int(grade.argmax()), int(native.argmax())
            record = {
                "length": len(ids),
                "bos_count": ids.count(tok.bos_token_id),
                "read_ids": ids[: pos + 1],
                "last_ids": ids[-4:],
                "last_text": tok.decode(ids[-4:]),
                "last_token": tok.decode(ids[-1:]),
                "stable_boundary": whole[: len(ids)] == ids,
                "whole_last_tokens": [tok.decode([k]) for k in whole[-3:]],
                "grade_id": a,
                "native_id": b,
                "predicted": tok.decode([a]),
                "native": tok.decode([b]),
                "max_diff": (grade - native).abs().max().item(),
                "exact_logits": torch.equal(grade, native),
                "top5": [tok.decode([k]) for k in grade.topk(5).indices.tolist()],
                "grade_ok": next_token_matches_target(tok.decode([a]), target),
                "native_ok": next_token_matches_target(tok.decode([b]), target),
            }
            if "generation" not in errors:
                try:
                    generated = hf.generate(
                        input_ids=x,
                        attention_mask=torch.ones_like(x),
                        max_new_tokens=3,
                        do_sample=False,
                        use_cache=True,
                    )
                    gen_ids = generated[0, x.size(1) :].tolist()
                    record.update(
                        gen_ids=gen_ids,
                        gen_text=tok.decode(gen_ids),
                        gen_ok=next_token_matches_target(
                            tok.decode(gen_ids[:1]), target
                        ),
                    )
                except (
                    ValueError,
                    TypeError,
                    AttributeError,
                    RuntimeError,
                    KeyError,
                    IndexError,
                ):
                    errors["generation"] = traceback.format_exc()
                    print(errors["generation"], flush=True)
            row[mode] = record
        results.append(row)
        if i % 10 == 0 or i + 1 == len(cases):
            save("partial.json", results)
            print(
                "PROGRESS",
                i + 1,
                "raw/trim hits",
                *[sum(r[k]["grade_ok"] for r in results) for k in ("raw", "trim")],
                "sample",
                repr(row["raw"]["predicted"]),
                repr(row["trim"]["predicted"]),
                flush=True,
            )
    save("predictions.json", results)
    save("errors.json", errors)
    print("COMPLETE", len(results), flush=True)


if __name__ == "__main__":
    main()
