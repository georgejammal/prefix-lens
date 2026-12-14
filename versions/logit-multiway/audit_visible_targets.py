"""Export the token-level copying audit from the two frozen TAU run archives."""

import hashlib
import json
from pathlib import Path
import re

import torch
from transformers import AutoTokenizer

from lens_evals.readout_evals.readout_eval_items import load_readout_eval_items
from lens_evals.readout_evals.readout_evals import _item_readout_and_candidates


PROJECT = Path(__file__).resolve().parents[1]
STORAGE = Path(__file__).resolve().parents[1] / "cache"
TASKS = ("association", "poetry")
MODELS = {
    "qwen": (
        "Qwen--Qwen3.6-27B",
        "1cda14dd71a3f47115850eb790f416f165da1cb5",
        PROJECT / "artifacts/hessian-all-v1",
        329,
    ),
    "olmo": (
        "allenai--Olmo-3-7B-Instruct",
        "6e5971d9eba42665f5bd5a0fcf047f299ce1dccc",
        STORAGE / "olmo-depth-hessian-v1",
        227,
    ),
}


class Encoder:
    def __init__(self, snapshot):
        self.tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
        # HFLensModel enables BOS on every tokenizer that supports this setting.
        if self.tokenizer.bos_token_id is not None and hasattr(
            self.tokenizer, "add_bos_token"
        ):
            self.tokenizer.add_bos_token = True

    def encode(self, text, *, max_length=512):
        return self.tokenizer(
            text, return_tensors="pt", truncation=True, max_length=max_length
        ).input_ids


def archive(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def main():
    items = {
        (x.eval_slug, x.name): x
        for x in load_readout_eval_items(
            str(
                Path(__file__).resolve().parents[2]
                / "third_party/jpp_lens/data/jlens/evaluations"
            ),
            slugs=TASKS,
        )
    }
    run = PROJECT / "prompt-selected-run"
    raw = (run / "visible-prompts.json").read_bytes()
    bank = PROJECT / "artifacts/multiway-v1/prefix"
    assert (bank / "done").read_text().strip() == hashlib.sha256(raw).hexdigest()
    visible = {r["uid"]: r["text"] for r in json.loads(raw)["released"]}
    uids = {
        tuple(k): uid
        for uid, k in json.loads((run / "cache-index.json").read_text())[
            "released"
        ].items()
    }
    rows = []
    for model, (name, revision, near, n_eval) in MODELS.items():
        encoder = Encoder(
            PROJECT / "hf/hub" / f"models--{name}" / "snapshots" / revision
        )
        decode = encoder.tokenizer.decode
        index = 0
        for path in sorted(near.glob("eval-*.pt")):
            batch = archive(path)
            for key, pos, labels in zip(
                batch["keys"], batch["positions"], batch["labels"], strict=True
            ):
                key = tuple(key)
                i = index
                index += 1
                if key[0] not in TASKS:
                    continue
                item = items[key]
                spec = _item_readout_and_candidates(encoder, item, 512)
                assert (
                    spec.candidate_ids_by_intermediate == labels
                    and spec.readout_position == pos
                ), (
                    model,
                    key,
                    spec.candidate_ids_by_intermediate,
                    labels,
                    spec.readout_position,
                    pos,
                )
                assert len(item.intermediates) == len(labels) == 1, key
                full_ids = spec.input_ids_Int_1S[0].tolist()
                ids = full_ids[: pos + 1]
                if model == "qwen":
                    uid = uids[key]
                    assert encoder.encode(visible[uid])[0].tolist() == ids, key
                else:
                    uid = f"released-{i:03d}"
                    entry = archive(STORAGE / "olmo-multiway-v1/prefix" / f"{i:03d}.pt")
                    assert tuple(entry["key"]) == key and list(entry["ids"]) == ids, key
                target, accepted = next(iter(labels.items()))
                visible_text = decode(
                    ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
                )
                suffix = decode(
                    full_ids[pos + 1 :],
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )
                word = re.compile(
                    r"(?<!\w)" + re.escape(target) + r"(?!\w)", flags=re.IGNORECASE
                )
                matches = [j for j, token in enumerate(ids) if token in accepted]
                assert (
                    (bool(suffix) and "\n" in decode(ids[-1:]))
                    if key[0] == "poetry"
                    else not suffix
                )
                rows.append(
                    dict(
                        model=model,
                        task=key[0],
                        item=key[1],
                        uid=uid,
                        cache_index=i,
                        target=target,
                        readout_index=pos,
                        accepted_ids=accepted,
                        visible_ids=ids,
                        token_match_positions=matches,
                        word_match_spans=[
                            m.span() for m in word.finditer(visible_text)
                        ],
                        visible_text=visible_text,
                        withheld_text=suffix,
                    )
                )
        assert index == n_eval
    print(json.dumps(rows, ensure_ascii=False))


if __name__ == "__main__":
    main()
