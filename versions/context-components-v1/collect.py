"""Reproduce the frozen readout task splits. Cache the features once before screening."""

import sys, time, json, logging
from collections import Counter
import torch
from workspace_lens import get_hf_model
from lens_evals.readout_evals.readout_eval_items import (
    load_readout_eval_items,
    MACRO_EVALS,
    filter_items_by_correctness,
    split_fitting_items,
)
from lens_evals.readout_evals.readout_evals import (
    _item_readout_and_candidates,
    ReadoutEvalRunner,
)
from lens_evals.eval_utils import all_non_semantic_token_ids
from common import (
    HERE,
    ROOT,
    OUT,
    STORE,
    CHECKPOINTS,
    LAYERS,
    OLMO,
    GEMMA,
    digest,
    save,
    start,
    read,
)
from features import extract


def manifest(kind, model, n):
    dest = OUT / kind
    dest.mkdir(exist_ok=True, parents=True)
    name = OLMO if kind == "olmo" else GEMMA
    tasks = load_readout_eval_items(slugs=MACRO_EVALS)
    runner = ReadoutEvalRunner(model, {}, layers=list(range(n)), max_seq_len=512)
    if kind == "olmo":
        csv = ROOT / "results/R1/Olmo-3-7B-Instruct/correctness.csv"
        mask = json.loads((HERE / "masks.json").read_text())[kind]
    else:
        csv = dest / "correctness.csv"
        if not csv.is_file():
            print("GRADING", len(tasks))
            df = runner.grade_model_correctness(tasks, hf_model_name=name)
            df.to_csv(csv.with_suffix(".tmp"), index=False)
            csv.with_suffix(".tmp").replace(csv)
        mask = sorted(
            all_non_semantic_token_ids(model.tokenizer, model._lm_head.weight.size(0))
        )
    filtered = filter_items_by_correctness(
        tasks, hf_model_name=name, correctness_csv=str(csv)
    )
    dev, test = split_fitting_items(runner.scoreable_items(filtered), seed=0)
    data = {"mask": mask}
    for split, items in [("dev", dev), ("test", test)]:
        data[split] = []
        for i, item in enumerate(items):
            rec = _item_readout_and_candidates(model, item, 512)
            ids = rec.input_ids_Int_1S[0, : rec.readout_position + 1].tolist()
            labels = rec.candidate_ids_by_intermediate
            assert len(ids) > 2 and all(set(v) - set(mask) for v in labels.values()), (
                item.name,
                labels,
            )
            data[split].append(
                dict(
                    task=item.eval_slug, item=item.name, index=i, ids=ids, labels=labels
                )
            )
        print(
            "SPLIT", split, len(items), Counter(x.eval_slug for x in items), len(mask)
        )
        assert len(set(x.eval_slug for x in items)) == 5
    if kind == "olmo":
        old = json.loads((HERE / "olmo.json").read_text())
        assert len(old) == len(test) == 227
        for a, b in zip(old, data["test"]):
            assert all(a[k] == b[k] for k in ("task", "item", "index", "ids"))
            assert {k: sorted(v) for k, v in a["labels"].items()} == {
                k: sorted(v) for k, v in b["labels"].items()
            }
        data["test"] = old
    assert not {(x.eval_slug, x.name) for x in dev}.intersection(
        (x.eval_slug, x.name) for x in test
    )
    save(dest / "manifest.json", data)
    return data


@torch.no_grad()
def main(kind):
    start()
    logging.getLogger("lens_evals.readout_evals.readout_evals").setLevel(logging.ERROR)
    n = LAYERS[kind]
    print("CHECKPOINT", kind, CHECKPOINTS[kind])
    model = get_hf_model(
        str(CHECKPOINTS[kind]), attn_implementation="sdpa", device_map={"": 0}
    )
    model._hf_model.eval().requires_grad_(False)
    assert (
        model.n_layers == n + 1
        and model._lm_head.weight.dtype == torch.bfloat16
        and model._logit_softcap is None
    )
    print("LOADED", model.n_layers, model.d_model)
    cases = manifest(kind, model, n)
    folder = STORE / kind
    sig = digest("collect.py", "features.py", "common.py")
    # Save only the decoder parameters needed for all downstream readouts.
    save(
        folder / "decoder.pt",
        dict(
            head=model._lm_head.weight.detach().cpu().clone(),
            gain=model._final_norm.weight.detach().cpu(),
            eps=getattr(model._final_norm, "eps", None)
            or model._final_norm.variance_epsilon,
            signature=sig,
        ),
    )
    t = time.monotonic()
    for split in ["dev", "test"]:
        for i, case in enumerate(cases[split]):
            path = folder / split / f"{i:03d}.pt"
            if path.exists():
                prev = read(path)
                assert prev["signature"] == sig and prev["ids"] == case["ids"]
                continue
            names, data, checks = extract(
                model, torch.tensor([case["ids"]], device="cuda"), n
            )
            save(
                path,
                dict(
                    ids=case["ids"],
                    index=i,
                    names=names,
                    data=data.cpu(),
                    min_cos=checks,
                    signature=sig,
                ),
            )
            if i in (0, 1) or (i + 1) % 25 == 0 or i + 1 == len(cases[split]):
                print(
                    "SAVED",
                    kind,
                    split,
                    i + 1,
                    len(cases[split]),
                    data.shape,
                    min(checks),
                    round(time.monotonic() - t, 2),
                )
        print("DONE", split)
    print("COMPLETE", kind, "peakGB", torch.cuda.max_memory_allocated() / 1e9)


if __name__ == "__main__":
    main(sys.argv[1])
