"""Reconstruct the paper-checkpoint split using its official tokenizer and released grades."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from transformers import AutoTokenizer
from lens_evals.readout_evals.readout_evals import ReadoutEvalRunner
from lens_evals.readout_evals.readout_eval_items import (
    load_recipe_items,
    load_readout_eval_items,
    MACRO_EVALS,
    split_fitting_items,
    non_semantic_token_ids,
)
from workspace_lens.utils import token_ids_sha256, get_position_mask_with_early_skips


def main():
    p = argparse.ArgumentParser()
    p.add_argument("tokenizer")
    p.add_argument("output", type=Path)
    args = p.parse_args()
    out = args.output.resolve()
    tok = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)

    def encode(s, max_length):
        return tok(
            s, return_tensors="pt", truncation=True, max_length=max_length
        ).input_ids

    runner = ReadoutEvalRunner(
        SimpleNamespace(tokenizer=tok, encode=encode),
        {},
        layers=[8, 16, 24, 32, 40, 48, 56],
    )
    raw, kept = load_readout_eval_items(slugs=MACRO_EVALS), load_recipe_items()
    scoreable = runner.scoreable_items(kept)
    fit, held = split_fitting_items(scoreable, seed=0)
    status = {
        (x.eval_slug, x.name): state
        for xs, state in [
            (raw, "incorrect"),
            (kept, "unscoreable"),
            (fit, "fit"),
            (held, "held-out"),
        ]
        for x in xs
    }
    frame = pd.DataFrame(
        [dict(eval=t, item=n, split=s) for (t, n), s in status.items()]
    )
    frame.to_csv(out / "published-model-split.csv", index=False)
    config = json.loads((Path(args.tokenizer) / "config.json").read_text())
    vocab = config.get("text_config", config)["vocab_size"]
    excluded = non_semantic_token_ids(
        tok, vocab_size=vocab, items=load_readout_eval_items()
    )
    rows = []
    for i, s in enumerate(json.loads((out / "wikitext-prompts.json").read_bytes())):
        ids = encode(s, 128)
        rows.append(
            dict(
                prompt=i,
                token_sha256=token_ids_sha256(ids[0]),
                tokens=ids.shape[1],
                kept=int(get_position_mask_with_early_skips(ids.shape[1], 16).sum()),
            )
        )
    pd.DataFrame(rows).to_csv(out / "published-model-wikitext-tokens.csv", index=False)
    result = {
        "checkpoint": "Qwen/Qwen3.6-27B",
        "tokenizer_revision": "1cda14dd71a3f47115850eb790f416f165da1cb5",
        "tokenizer_sha256": hashlib.sha256(
            (Path(args.tokenizer) / "tokenizer.json").read_bytes()
        ).hexdigest(),
        "vocabulary_size": vocab,
        "excluded_token_count": len(excluded),
        "counts": pd.crosstab(frame["eval"], frame["split"]).to_dict(),
        "jacobian_fit_positions": sum(x["kept"] for x in rows[:64]),
    }
    (out / "published-model-audit.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
