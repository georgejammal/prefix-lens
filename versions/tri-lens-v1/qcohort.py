"""Score only whole, single-token intermediate concepts on digit-splitting models."""

from collect_olmo import (
    HERE,
    SOURCE,
    ROOT,
    load,
    candidate_token_ids,
    ORDER_OPS_SYNONYMS,
)
from collections import Counter
from pathlib import Path


def prepare(m, mask, base=ROOT / "results", source=SOURCE):
    folder = base / "concept-routing-v1/qwen"
    existing = load(folder / "manifest.json")
    # The model loader starts from the generic nonsemantic exclusion mask.
    # Use the frozen evaluation mask for all baselines and all new readers.
    generic = set(mask)
    mask = existing["mask"]
    assert set(mask) == set(load(base / "figure1-all-v1/qwen/cohort.json")["mask"])
    sets = {k: existing[k] for k in ["dev", "test"]}
    tok = m.tokenizer

    def forms(s):
        return candidate_token_ids(tok, s, expand_order_ops_synonyms=True)

    spare = {i for s in ORDER_OPS_SYNONYMS for i in forms(s)}
    diff = generic.symmetric_difference(mask)
    assert not diff - spare - set(range(248070, 248077)), sorted(diff - spare)
    amask = sorted(set(mask) - spare)
    assert set(amask) == set(mask)
    print("MASK", len(generic), len(mask), sorted(diff))
    synthetic = load(HERE / "same.json")
    counts = {}
    for split in ["fit", "same_fit", "official", "contrast", "same_test"]:
        rows = (
            synthetic[split] if split in synthetic else load(source / f"{split}.json")
        )

        def item(row, idx):
            task = row.get("task", "arithmetic")
            x = row["gold"] if "gold" in row else row["intermediates"][0]
            y = row["foil"]
            ids = m.encode(row["prompt"])[0].tolist()
            a, b = forms(x), forms(y)
            if not a or set(a) & set(b):
                return
            out = dict(
                index=idx,
                item=row["name"],
                ids=ids,
                task=task,
                gold=x,
                foil=y,
                answer=row.get("answer", row.get("target")),
            )
            if split == "official":
                # All scorable target numbers enter Recall. Only dual-scorable rows enter comparisons.
                labels = {"accepted": a}
                if b:
                    labels["alt"] = b
                u, v = [tok(s, add_special_tokens=False).input_ids for s in [x, y]]
                literal = len(u) == 1 and len(v) == 1
                if literal:
                    labels.update(y=u, foil=v)
                out.update(labels=labels, literal=literal, no_foil=not b)
            else:
                if not b or set(ids).intersection(a + b):
                    return
                out["labels"] = dict(y=a, foil=b)
            assert all(
                set(v) - set(amask if task == "arithmetic" else mask)
                for v in out["labels"].values()
            )
            return out

        outs = [item(r, i) for i, r in enumerate(rows)]
        if split == "official":
            keep = [r for r in outs if r]
        else:
            keep = []
            for a, b in zip(outs[::2], outs[1::2], strict=True):
                if not a or not b:
                    continue
                assert a["gold"] == b["foil"] and b["gold"] == a["foil"]
                if split.startswith("same"):
                    assert a["answer"] == b["answer"]
                keep.extend([a, b])
        counts[split] = [len(keep), len(rows)]
        print("SCOREABLE", split, counts[split], Counter(c["task"] for c in keep))
        sets[split] = keep
    train = {tuple(r["ids"]) for k in ["dev", "fit", "same_fit"] for r in sets[k]}
    assert not any(
        tuple(r["ids"]) in train
        for k in ["test", "official", "contrast", "same_test"]
        for r in sets[k]
    )
    return dict(
        sets=sets,
        heads=load(folder / "plan.json")["fixed_heads"]["fixed_mix"],
        mask=sorted(mask),
        amask=amask,
        counts=counts,
    )


if __name__ == "__main__":
    from transformers import PreTrainedTokenizerFast
    import torch
    from types import SimpleNamespace

    tok = PreTrainedTokenizerFast(
        tokenizer_file=str(HERE.parent / "q27tok/tokenizer.json")
    )
    model = SimpleNamespace(
        tokenizer=tok, encode=lambda s: torch.tensor([tok(s).input_ids])
    )
    base = HERE.parents[1] / "outputs"
    from lens_evals.eval_utils import all_non_semantic_token_ids

    meta = prepare(
        model,
        all_non_semantic_token_ids(tok, 248320),
        base,
        HERE.parent / "arith-route-v1",
    )
    print(
        "OFFICIAL foil and literal",
        sum(not c["no_foil"] for c in meta["sets"]["official"]),
        sum(c["literal"] for c in meta["sets"]["official"]),
    )
